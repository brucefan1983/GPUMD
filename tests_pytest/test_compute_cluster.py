"""Comprehensive concurrency, graph-topology, boundary-condition, 64-bit overflow,
OVITO/SciPy partition-equivalence, dynamic MD/MC, and input-validation tests for
the `compute_cluster` Action.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read, write
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    from ovito.io.ase import ase_to_ovito
    from ovito.modifiers import ClusterAnalysisModifier

    HAS_OVITO = True
except ImportError:
    HAS_OVITO = False

pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_UNEP = (
    REPO_ROOT
    / "potentials"
    / "nep"
    / "Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt"
)
_LOCAL_UNEP = Path(
    "/home/cj/workspaces/gpumd_compute_sro/potentials/"
    "Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt"
)
UNEP_POTENTIAL = _REPO_UNEP if _REPO_UNEP.exists() else _LOCAL_UNEP


def _write_lj_potential(path: Path, symbols: list[str], cutoff: float = 2.5) -> None:
    k = len(symbols)
    lines = [f"lj {k} " + " ".join(symbols)]
    for _ in range(k):
        for _ in range(k):
            lines.append(f"1.0e-6 1.5 {cutoff:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_extxyz(path: Path, atoms: Atoms, groups: list[int] | None = None) -> None:
    atoms_copy = atoms.copy()
    if groups is not None:
        atoms_copy.arrays["group"] = np.asarray(groups, dtype=int)
    write(path, atoms_copy, format="extxyz")


def _run_gpumd(gpumd_command: list[str], workdir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        gpumd_command,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


def _parse_cluster_out(
    path: Path,
) -> tuple[list[list[str]], list[tuple[int, int, int, int, float, float, float, list[int]]]]:
    headers: list[list[str]] = []
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            headers.append(line.lstrip("#").split())
        else:
            parts = line.split()
            step = int(parts[0])
            n_sel = int(parts[1])
            n_clust = int(parts[2])
            s_max = int(parts[3])
            s_num = float(parts[4])
            s_wt = float(parts[5])
            s_wt_excl = float(parts[6])
            histo = [int(x) for x in parts[7:]]
            rows.append((step, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, histo))
    return headers, rows


def _stats_from_sizes(
    sizes: np.ndarray, n_selected: int, min_size: int = 1, histo_bins: int = 0
) -> tuple[int, int, int, float, float, float, list[int]]:
    valid = sizes[sizes >= min_size].astype(np.int64)
    n_clust = int(len(valid))
    if n_clust == 0:
        return (n_selected, 0, 0, 0.0, 0.0, 0.0, [0] * histo_bins)
    s_max = int(np.max(valid))
    sum1 = int(np.sum(valid))
    sum2 = int(np.sum(valid * valid))
    s_num = sum1 / n_clust
    s_wt = sum2 / sum1
    s_wt_excl = (sum2 - s_max * s_max) / (sum1 - s_max) if sum1 > s_max else 0.0
    histo: list[int] = []
    if histo_bins > 0:
        counts = [0] * histo_bins
        for sz in valid:
            b = int(sz) - min_size
            if b >= histo_bins:
                b = histo_bins - 1
            counts[b] += 1
        histo = counts
    return (n_selected, n_clust, s_max, s_num, s_wt, s_wt_excl, histo)


def _scipy_cluster_reference(
    atoms: Atoms,
    rc: float,
    selected_mask: np.ndarray | None = None,
    min_size: int = 1,
    histo_bins: int = 0,
) -> tuple[int, int, int, float, float, float, list[int]]:
    n_total = len(atoms)
    if selected_mask is None:
        sel_idx = np.arange(n_total)
    else:
        sel_idx = np.flatnonzero(selected_mask)
    m = len(sel_idx)
    if m == 0:
        return (0, 0, 0, 0.0, 0.0, 0.0, [0] * histo_bins)

    pos = atoms.get_positions()[sel_idx]
    cell = np.asarray(atoms.get_cell().array, dtype=float)
    inv_cell = np.linalg.inv(cell)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)

    diff = pos[:, None, :] - pos[None, :, :]
    frac = diff @ inv_cell
    for d in range(3):
        if pbc[d]:
            frac[..., d] -= np.round(frac[..., d])
    mic_diff = frac @ cell
    d2 = np.sum(mic_diff * mic_diff, axis=-1)
    adj = (d2 <= rc * rc) & (~np.eye(m, dtype=bool))
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    return _stats_from_sizes(sizes, m, min_size=min_size, histo_bins=histo_bins)


def _ovito_cluster_reference(
    atoms: Atoms,
    rc: float,
    selected_mask: np.ndarray | None = None,
    min_size: int = 1,
    histo_bins: int = 0,
) -> tuple[int, int, int, float, float, float, list[int]]:
    assert HAS_OVITO, "OVITO is required for OVITO parity checks"
    if selected_mask is not None:
        sub_atoms = atoms[selected_mask]
    else:
        sub_atoms = atoms.copy()
    m = len(sub_atoms)
    if m == 0:
        return (0, 0, 0, 0.0, 0.0, 0.0, [0] * histo_bins)
    data = ase_to_ovito(sub_atoms)
    mod = ClusterAnalysisModifier(cutoff=rc, sort_by_size=True)
    data.apply(mod)
    sizes = np.asarray(data.tables["clusters"]["Cluster Size"][...], dtype=np.int64)
    return _stats_from_sizes(sizes, m, min_size=min_size, histo_bins=histo_bins)


def _run_single_snapshot_cluster(
    tmp_path: Path,
    gpumd_command: list[str],
    atoms: Atoms,
    cluster_cmd: str,
    groups: list[int] | None = None,
) -> tuple[list[list[str]], list[tuple[int, int, int, int, float, float, float, list[int]]]]:
    symbols = sorted(set(atoms.get_chemical_symbols()))
    _write_extxyz(tmp_path / "model.xyz", atoms, groups=groups)
    _write_lj_potential(tmp_path / "lj.txt", symbols=symbols, cutoff=2.0)
    run_in = "\n".join(
        [
            "potential lj.txt",
            "velocity 1.0e-12",
            "time_step 0.0",
            "ensemble nve",
            cluster_cmd,
            "run 1",
        ]
    )
    (tmp_path / "run.in").write_text(run_in + "\n", encoding="utf-8")
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"
    return _parse_cluster_out(tmp_path / "cluster.out")


def test_race_star_hub_and_three_atom_counterexample(tmp_path, gpumd_command):
    """Directly tests the (2-3, 1-3) concurrent hooking race counterexample:
    1) Minimal 3-atom L-triplet with center atom given highest index and spokes at 0, 1;
    2) 2,000 disjoint 7-atom 3D orthogonal stars (14,000 atoms) where every hub is placed
       at the END of the atom array while its 6 spokes are scattered across earlier GPU thread
       blocks so 6 threads concurrently attempt to hook `parent[hub]` to 6 smaller roots.
       A single-shot `atomicMin` without CAS retry drops spokes and fails this test;
       `unite_roots_cas` must yield exactly 2,000 clusters of size 7 + 1 cluster of size 3.
    """
    rc = 2.0
    d_spoke = 0.92 * rc  # spoke-spoke distance is sqrt(2)*0.92*rc = 1.301*rc > rc
    spoke_offsets = np.array(
        [
            [d_spoke, 0.0, 0.0],
            [-d_spoke, 0.0, 0.0],
            [0.0, d_spoke, 0.0],
            [0.0, -d_spoke, 0.0],
            [0.0, 0.0, d_spoke],
            [0.0, 0.0, -d_spoke],
        ]
    )

    spacing = 6.5  # inter-star gap >= 6.5 - 2*1.84 = 2.82 A > rc = 2.0 A, strictly disjoint
    nx_grid, ny_grid, nz_grid = 20, 10, 10
    centers = []
    for ix in range(nx_grid):
        for iy in range(ny_grid):
            for iz in range(nz_grid):
                centers.append([8.0 + ix * spacing, 8.0 + iy * spacing, 8.0 + iz * spacing])
    centers_arr = np.array(centers)

    spokes_blocks = [centers_arr + spoke_offsets[s] for s in range(6)]
    tri_center = np.array([[142.0, 75.0, 75.0]])
    tri_spoke0 = tri_center + np.array([[d_spoke, 0.0, 0.0]])
    tri_spoke1 = tri_center + np.array([[0.0, d_spoke, 0.0]])

    all_pos = np.vstack([tri_spoke0, tri_spoke1, *spokes_blocks, centers_arr, tri_center])
    atoms = Atoms("Cu" * len(all_pos), positions=all_pos, cell=[150.0, 85.0, 85.0], pbc=True)

    _, rows = _run_single_snapshot_cluster(
        tmp_path, gpumd_command, atoms, f"compute_cluster 1 {rc} histo 8"
    )
    assert len(rows) == 1
    _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, histo = rows[0]

    assert n_sel == 14003
    assert n_clust == 2001
    assert s_max == 7
    assert histo[2] == 1  # s = 3 (the 3-atom counterexample)
    assert histo[6] == 2000  # s = 7 (all 2,000 7-atom stars intact, zero lost merges!)
    expected_num = 14003 / 2001
    expected_wt = (2000 * 49 + 9) / 14003
    assert s_num == pytest.approx(expected_num, abs=1e-5)
    assert s_wt == pytest.approx(expected_wt, abs=1e-5)

    if HAS_OVITO:
        ov = _ovito_cluster_reference(atoms, rc, histo_bins=8)
        assert (n_sel, n_clust, s_max, histo) == (ov[0], ov[1], ov[2], ov[6])


def test_long_periodic_wrapping_chain_and_branching_tree(tmp_path, gpumd_command):
    """Tests deep pointer-jumping flattening on:
    1) A 4,000-atom closed 1D helical chain winding 40 turns and wrapping across the `z`
       periodic boundary (`d_1 = 1.257 A <= rc = 1.60 A`, `d_2 = 2.512 A > rc`, inter-turn
       pitch `3.50 A > rc`);
    2) A cycle-free 3D branching spatial tree placed in a disjoint region of the box.
    """
    rc = 1.60
    m_chain = 4000
    lz = 140.0  # 40 turns of 100 atoms -> 3.50 A pitch per turn (> rc), wraps cleanly across z=140
    k = np.arange(m_chain, dtype=float)
    theta = 2.0 * np.pi * k / 100.0
    chain_pos = np.column_stack(
        [
            30.0 + 20.0 * np.cos(theta),
            30.0 + 20.0 * np.sin(theta),
            (k / m_chain) * lz,
        ]
    )

    # Disjoint cycle-free branching tree in x in [65, 110], y in [20, 100], z = 70
    tree_pos = [[65.0, 60.0, 70.0]]
    frontier = [(np.array([65.0, 60.0, 70.0]), 16)]
    while frontier:
        curr, span_steps = frontier.pop(0)
        p = curr.copy()
        for _ in range(span_steps):
            p = p + np.array([1.2, 0.0, 0.0])
            tree_pos.append(p.tolist())
        if span_steps >= 4:
            for sign in (-1.0, 1.0):
                q = p.copy()
                for _ in range(span_steps):
                    q = q + np.array([0.0, sign * 1.2, 0.0])
                    tree_pos.append(q.tolist())
                frontier.append((q, span_steps // 2))
    tree_arr = np.array(tree_pos)

    rng = np.random.default_rng(2026)
    all_pos = np.vstack([chain_pos, tree_arr])
    perm = rng.permutation(len(all_pos))
    atoms = Atoms(
        "Mo" * len(all_pos), positions=all_pos[perm], cell=[120.0, 120.0, lz], pbc=True
    )

    _, rows = _run_single_snapshot_cluster(tmp_path, gpumd_command, atoms, f"compute_cluster 1 {rc}")
    _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, _ = rows[0]

    ref = _ovito_cluster_reference(atoms, rc) if HAS_OVITO else _scipy_cluster_reference(atoms, rc)
    assert n_sel == ref[0] == m_chain + len(tree_arr)
    assert n_clust == ref[1] == 2
    assert s_max == ref[2] == m_chain
    assert s_num == pytest.approx(ref[3], abs=1e-5)
    assert s_wt == pytest.approx(ref[4], abs=1e-5)
    assert s_wt_excl == pytest.approx(ref[5], abs=1e-5) == pytest.approx(len(tree_arr), abs=1e-5)


def test_permutation_invariance_near_percolation(tmp_path, gpumd_command):
    """Verifies that cluster statistics are 100% invariant across 10 random atom-index
    permutations on a complex 2,500-atom percolating random graph, and match SciPy & OVITO.
    """
    rng = np.random.default_rng(42)
    n_atoms = 2500
    box_len = 32.0
    rc = 2.65  # near 3D continuum percolation threshold -> rich cluster size distribution
    base_pos = rng.uniform(0.0, box_len, size=(n_atoms, 3))
    base_atoms = Atoms("Cu" * n_atoms, positions=base_pos, cell=[box_len] * 3, pbc=True)

    ref_scipy = _scipy_cluster_reference(base_atoms, rc, min_size=1, histo_bins=12)
    if HAS_OVITO:
        ref_ovito = _ovito_cluster_reference(base_atoms, rc, min_size=1, histo_bins=12)
        assert ref_scipy[:3] == ref_ovito[:3]
        assert ref_scipy[6] == ref_ovito[6]

    for trial in range(10):
        sub = tmp_path / f"perm_{trial}"
        sub.mkdir()
        perm = rng.permutation(n_atoms)
        perm_atoms = Atoms("Cu" * n_atoms, positions=base_pos[perm], cell=[box_len] * 3, pbc=True)
        _, rows = _run_single_snapshot_cluster(
            sub, gpumd_command, perm_atoms, f"compute_cluster 1 {rc} histo 12"
        )
        _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, histo = rows[0]
        assert (n_sel, n_clust, s_max) == ref_scipy[:3]
        assert histo == ref_scipy[6]
        assert s_num == pytest.approx(ref_scipy[3], abs=1e-5)
        assert s_wt == pytest.approx(ref_scipy[4], abs=1e-5)
        assert s_wt_excl == pytest.approx(ref_scipy[5], abs=1e-5)


def test_sw_formula_and_64bit_sum_s2_overflow_protection(tmp_path, gpumd_command):
    """1) Verifies exact S_w formula on 1 cluster of 500 atoms + monomers (reviewer check);
    2) Verifies 64-bit `sum_s2` does NOT overflow when a single giant cluster has
       N = 68,921 atoms (`s^2 = 4,750,104,241 > 2^32 - 1 = 4,294,967,295`).
    """
    # Part 1: 1 compact cluster of 500 atoms + 4,500 isolated monomers (N = 5,000)
    rc = 3.0
    bcc_blob = bulk("Mo", "bcc", a=3.15, cubic=True) * (7, 7, 6)  # 588 atoms -> slice 500
    blob_pos = bcc_blob.get_positions()[:500] + np.array([10.0, 10.0, 10.0])
    gx, gy, gz = np.meshgrid(
        np.arange(15) * 5.0 + 45.0,
        np.arange(15) * 5.0 + 45.0,
        np.arange(20) * 5.0 + 45.0,
        indexing="ij",
    )
    mono_pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])[:4500]
    pos_5k = np.vstack([mono_pos, blob_pos])
    atoms_5k = Atoms("Mo" * 5000, positions=pos_5k, cell=[135.0, 135.0, 155.0], pbc=True)

    sub1 = tmp_path / "sw_min1"
    sub1.mkdir()
    _, rows1 = _run_single_snapshot_cluster(sub1, gpumd_command, atoms_5k, f"compute_cluster 1 {rc}")
    _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, _ = rows1[0]
    assert (n_sel, n_clust, s_max) == (5000, 4501, 500)
    assert s_num == pytest.approx(5000 / 4501, abs=1e-5)
    assert s_wt == pytest.approx((500**2 + 4500) / 5000, abs=1e-5)  # 50.9
    assert s_wt_excl == pytest.approx(1.0, abs=1e-6)

    sub2 = tmp_path / "sw_min2"
    sub2.mkdir()
    _, rows2 = _run_single_snapshot_cluster(
        sub2, gpumd_command, atoms_5k, f"compute_cluster 1 {rc} min_size 2"
    )
    _, n_sel2, n_clust2, s_max2, s_num2, s_wt2, s_wt_excl2, _ = rows2[0]
    assert (n_sel2, n_clust2, s_max2) == (5000, 1, 500)
    assert s_num2 == pytest.approx(500.0, abs=1e-5)
    assert s_wt2 == pytest.approx(500.0, abs=1e-5)
    assert s_wt_excl2 == pytest.approx(0.0, abs=1e-6)

    # Part 2: Single giant cluster of N = 68,921 atoms (41^3 SC lattice, a = 2.5 A, rc = 2.6 A)
    # s^2 = 68921^2 = 4,750,104,241 > UINT32_MAX (4,294,967,295)!
    sub3 = tmp_path / "giant_64bit"
    sub3.mkdir()
    n_side = 41
    a_lat = 2.5
    ix, iy, iz = np.meshgrid(np.arange(n_side), np.arange(n_side), np.arange(n_side), indexing="ij")
    giant_pos = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]) * a_lat
    atoms_giant = Atoms(
        "Cu" * len(giant_pos),
        positions=giant_pos,
        cell=[n_side * a_lat] * 3,
        pbc=True,
    )
    _, rows3 = _run_single_snapshot_cluster(sub3, gpumd_command, atoms_giant, "compute_cluster 1 2.6")
    _, n_sel3, n_clust3, s_max3, s_num3, s_wt3, s_wt_excl3, _ = rows3[0]
    assert (n_sel3, n_clust3, s_max3) == (68921, 1, 68921)
    assert s_num3 == pytest.approx(68921.0, abs=1e-4)
    assert s_wt3 == pytest.approx(68921.0, abs=1e-4)
    assert s_wt_excl3 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "pbc_flags",
    [
        (True, True, True),
        (True, True, False),
        (True, False, False),
        (False, False, False),
    ],
)
def test_triclinic_and_nonperiodic_open_boundaries_ovito_parity(tmp_path, gpumd_command, pbc_flags):
    """Tests sheared triclinic cells and open non-periodic boundaries (including spallation-like
    atoms drifted far outside [0, L] along non-periodic axes) against SciPy & OVITO.
    """
    rng = np.random.default_rng(123 + sum(pbc_flags))
    cell = np.array(
        [
            [24.0, 0.0, 0.0],
            [5.5, 23.0, 0.0],
            [3.2, 4.1, 25.0],
        ]
    )
    n_atoms = 900
    rc = 2.8
    frac = rng.uniform(0.0, 1.0, size=(n_atoms, 3))
    for d in range(3):
        if not pbc_flags[d]:
            frac[:, d] = rng.uniform(-1.5, 2.8, size=n_atoms)
    pos = frac @ cell
    atoms = Atoms("Ta" * n_atoms, positions=pos, cell=cell, pbc=pbc_flags)

    _, rows = _run_single_snapshot_cluster(
        tmp_path, gpumd_command, atoms, f"compute_cluster 1 {rc} histo 10"
    )
    _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, histo = rows[0]

    ref = _scipy_cluster_reference(atoms, rc, histo_bins=10)
    assert (n_sel, n_clust, s_max) == ref[:3]
    assert histo == ref[6]
    assert s_num == pytest.approx(ref[3], abs=1e-5)
    assert s_wt == pytest.approx(ref[4], abs=1e-5)
    assert s_wt_excl == pytest.approx(ref[5], abs=1e-5)

    if HAS_OVITO:
        ov = _ovito_cluster_reference(atoms, rc, histo_bins=10)
        assert (n_sel, n_clust, s_max, histo) == (ov[0], ov[1], ov[2], ov[6])


def test_intermediate_four_cell_box_thin_slab_and_dilute_box(tmp_path, gpumd_command):
    """Verifies common `Box::is_small_box`, `find_cell_list`, and `get_neighbor_cell_offset_range`
    across three boundary regimes:
    1) Intermediate periodic boxes (`2.0 * rc < thickness < 2.5 * rc`, i.e., `num_bins == 4` per
       axis so `get_neighbor_cell_offset_range` visits each of the 4 cells once without wrap
       duplication);
    2) Non-periodic thin slab (`pbc = (True, True, False)` with `Lz <= 2.0 * rc`, allowed because
       `Box::is_small_box` checks periodic directions only);
    3) Ultra-dilute periodic box (`N_cells = 80^3 = 512,000 >> N = 6` atoms), exercising dynamic
       `cell_count_` / `cell_count_sum_` expansion inside `find_cell_list`.
    """
    rng = np.random.default_rng(20261202)

    # 1a) Minimal 4-cell periodic box: L = 8.20 A, rc = 4.0 A -> 2*rc = 8.00 < 8.20 < 2.5*rc = 10.00
    sub_min4 = tmp_path / "min_four_cells"
    sub_min4.mkdir()
    pos_small = np.array(
        [
            [0.20, 0.20, 0.20],
            [8.10, 0.20, 0.20],  # MIC dx = -0.30 -> connected!
            [4.10, 4.10, 4.10],  # distance sqrt(3*3.90^2) = 6.755 > 4.0 -> isolated!
        ]
    )
    atoms_small = Atoms("Cu3", positions=pos_small, cell=[8.20, 8.20, 8.20], pbc=True)
    _, rows_s = _run_single_snapshot_cluster(sub_min4, gpumd_command, atoms_small, "compute_cluster 1 4.0")
    assert rows_s[0][:4] == (1, 3, 2, 2)

    # 1b) 128-atom perturbed BCC box: L = 12.64 A, rc = 5.80 A -> 2*rc = 11.60 < 12.64 < 14.50 (num_bins = 4)
    sub_4cell = tmp_path / "alloy_four_cells"
    sub_4cell.mkdir()
    bcc4 = bulk("Mo", "bcc", a=3.16, cubic=True) * (4, 4, 4)
    bcc4.positions = np.mod(bcc4.positions + rng.normal(0.0, 0.12, size=bcc4.positions.shape), 12.64)
    syms4 = rng.choice(["Mo", "Ta", "V"], size=len(bcc4))
    bcc4.set_chemical_symbols(syms4.tolist())
    _, rows_4 = _run_single_snapshot_cluster(
        sub_4cell, gpumd_command, bcc4, "compute_cluster 1 5.80 types V histo 8"
    )
    mask_v = syms4 == "V"
    ref_4 = _scipy_cluster_reference(bcc4, 5.80, selected_mask=mask_v, histo_bins=8)
    assert rows_4[0][1:4] == ref_4[:3]
    assert rows_4[0][7] == ref_4[6]
    assert rows_4[0][4] == pytest.approx(ref_4[3], abs=1e-5)
    assert rows_4[0][5] == pytest.approx(ref_4[4], abs=1e-5)
    assert rows_4[0][6] == pytest.approx(ref_4[5], abs=1e-5)

    # 2) Non-periodic z thin slab: Lz = 6.0 A <= 2 * 4.20 = 8.40 A, Lx = Ly = 15.80 A > 8.40 A
    sub_slab = tmp_path / "thin_slab"
    sub_slab.mkdir()
    slab_coords = [
        [ix * 3.16 + 0.5, iy * 3.16 + 0.5, 1.0 + iz * 2.5]
        for ix in range(5)
        for iy in range(5)
        for iz in range(2)
    ]
    slab_pos = np.array(slab_coords, dtype=float) + rng.normal(0.0, 0.08, size=(len(slab_coords), 3))
    slab_pos[:, :2] = np.mod(slab_pos[:, :2], 15.80)
    slab_syms = rng.choice(["Mo", "V"], size=len(slab_pos), p=[0.65, 0.35])
    atoms_slab = Atoms(
        slab_syms.tolist(),
        positions=slab_pos,
        cell=[15.80, 15.80, 6.0],
        pbc=(True, True, False),
    )
    _, rows_slab = _run_single_snapshot_cluster(
        sub_slab, gpumd_command, atoms_slab, "compute_cluster 1 4.20 types V histo 6"
    )
    ref_slab = _scipy_cluster_reference(
        atoms_slab, 4.20, selected_mask=(slab_syms == "V"), histo_bins=6
    )
    assert rows_slab[0][1:4] == ref_slab[:3]
    assert rows_slab[0][7] == ref_slab[6]
    assert rows_slab[0][4] == pytest.approx(ref_slab[3], abs=1e-5)
    assert rows_slab[0][5] == pytest.approx(ref_slab[4], abs=1e-5)

    # 3) Dilute 100^3 A^3 vapor box with 6 atoms (N_cells = 80^3 = 512,000 >> N = 6)
    sub_dilute = tmp_path / "dilute_box"
    sub_dilute.mkdir()
    rc_d = 2.5
    pos_dilute = np.array(
        [
            [10.0, 10.0, 0.4],
            [10.0, 10.0, 99.1],  # MIC dz = -1.3 -> dimer across z=100 PBC!
            [50.0, 50.0, 50.0],
            [51.8, 50.0, 50.0],
            [53.6, 50.0, 50.0],  # trimer
            [80.0, 20.0, 70.0],  # monomer
        ]
    )
    atoms_dilute = Atoms("Ar6", positions=pos_dilute, cell=[100.0, 100.0, 100.0], pbc=True)
    _, rows_d = _run_single_snapshot_cluster(
        sub_dilute, gpumd_command, atoms_dilute, f"compute_cluster 1 {rc_d} histo 4"
    )
    _, n_sel, n_clust, s_max, _, _, _, histo = rows_d[0]
    assert (n_sel, n_clust, s_max, histo) == (6, 3, 3, [1, 1, 1, 0])


def test_group_types_intersection_empty_selection_and_multirun_append(tmp_path, gpumd_command):
    """Tests:
    - Intersection of `group` and `types <sym_1> <sym_2>`;
    - Empty active selection (`n_selected == 0` -> zeros, no NaN);
    - Consecutive `run` blocks appending headers & rows to `cluster.out`.
    """
    pos = np.array(
        [
            [5.0, 5.0, 5.0],  # 0: V, group 0 (excluded when group 0 1 selected)
            [5.8, 5.0, 5.0],  # 1: V, group 1 \
            [6.6, 5.0, 5.0],  # 2: Cr, group 1 -> V-Cr dimer in group 1
            [12.0, 5.0, 5.0],  # 3: Mo, group 1 (excluded when types V Cr selected!)
            [12.8, 5.0, 5.0],  # 4: V, group 1 -> isolated monomer once Mo #3 is excluded!
            [20.0, 20.0, 20.0],  # 5: Mo, group 2 (group 2 has ONLY Mo -> empty when types V Cr!)
        ]
    )
    atoms = Atoms(["V", "V", "Cr", "Mo", "V", "Mo"], positions=pos, cell=[30.0, 30.0, 30.0], pbc=True)
    groups = [0, 1, 1, 1, 1, 2]
    _write_extxyz(tmp_path / "model.xyz", atoms, groups=groups)
    _write_lj_potential(tmp_path / "lj.txt", symbols=["Cr", "Mo", "V"], cutoff=2.0)

    run_in = "\n".join(
        [
            "potential lj.txt",
            "velocity 1.0e-12",
            "time_step 0.0",
            "ensemble nve",
            "compute_cluster 1 1.5 group 0 1 types V Cr histo 3",
            "run 2",
            "ensemble nve",
            "compute_cluster 1 1.5 group 0 2 types V Cr histo 3",
            "run 1",
        ]
    )
    (tmp_path / "run.in").write_text(run_in + "\n", encoding="utf-8")
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    headers, rows = _parse_cluster_out(tmp_path / "cluster.out")
    assert len(headers) == 4
    assert headers[0] == ["compute_cluster", "1", "1.5", "min_size", "1", "histo", "3",
                          "group", "0", "1", "types", "V", "Cr"]
    assert headers[2] == headers[0][:9] + ["2"] + headers[0][10:]
    assert headers[1] == headers[3]
    assert headers[1][-3:] == ["count_s1", "count_s2", "count_s>=3"]
    assert len(rows) == 3
    for r in rows[:2]:
        assert r[1:4] == (3, 2, 2)
        assert r[4] == pytest.approx(1.5, abs=1e-6)
        assert r[5] == pytest.approx(5.0 / 3.0, abs=1e-5)
        assert r[6] == pytest.approx(1.0, abs=1e-6)
        assert r[7] == [1, 1, 0]
    assert rows[2] == (1, 0, 0, 0, 0.0, 0.0, 0.0, [0, 0, 0])


@pytest.mark.skipif(not UNEP_POTENTIAL.exists(), reason="UNEP-v1 potential not found locally")
def test_dynamic_alloy_npt_mc_parity_and_deterministic_zero_perturbation(tmp_path, gpumd_command):
    """1) Deterministic NVE run: verifies zero trajectory perturbation (`thermo.out` identical
       with and without `compute_cluster`);
    2) Stochastic variable-cell `npt_scr` + `mc canonical` species-swap run on BCC MoTaVW:
       verifies exact frame-by-frame parity against OVITO/SciPy as `atom.type` and `Box` evolve.
    """
    rng = np.random.default_rng(77)
    supercell = bulk("Mo", "bcc", a=3.16, cubic=True) * (4, 4, 4)  # 128 atoms
    symbols = rng.choice(["Mo", "Ta", "V", "W"], size=len(supercell), p=[0.35, 0.35, 0.15, 0.15])
    supercell.set_chemical_symbols(symbols.tolist())
    supercell.positions = np.mod(
        supercell.positions + rng.normal(0.0, 0.04, size=supercell.positions.shape),
        4 * 3.16,
    )
    vels = rng.normal(0.0, 0.01, size=supercell.positions.shape)
    vels -= np.mean(vels, axis=0, keepdims=True)
    supercell.set_velocities(vels)

    rc = 3.0  # 1NN BCC shell (~2.74 A < 3.0 A < 2NN 3.16 A)

    for mode in ("nve_with", "nve_base"):
        sub = tmp_path / mode
        sub.mkdir()
        write(sub / "model.xyz", supercell, format="extxyz")
        lines = [
            f"potential {UNEP_POTENTIAL}",
            "velocity 600 seed 20261201",
            "time_step 1.0",
            "ensemble nve",
            "dump_thermo 2",
        ]
        if mode == "nve_with":
            lines.append(f"compute_cluster 2 {rc} types V W histo 6")
        lines.append("run 10")
        (sub / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = _run_gpumd(gpumd_command, sub)
        assert res.returncode == 0, f"{mode} failed:\n{res.stdout}\n{res.stderr}"

    thermo_with = (tmp_path / "nve_with" / "thermo.out").read_text(encoding="utf-8")
    thermo_base = (tmp_path / "nve_base" / "thermo.out").read_text(encoding="utf-8")
    assert thermo_with == thermo_base

    sub_mc = tmp_path / "npt_mc"
    sub_mc.mkdir()
    write(sub_mc / "model.xyz", supercell, format="extxyz")
    mc_lines = [
        f"potential {UNEP_POTENTIAL}",
        "velocity 600",
        "time_step 1.0",
        "ensemble npt_scr 600 600 100 0 0 0 0 0 0 30 30 30 30 30 30 1000",
        "mc canonical 1 20 600 600",
        "dump_xyz 2 traj.xyz",
        f"compute_cluster 2 {rc} types V W histo 6",
        "run 10",
    ]
    (sub_mc / "run.in").write_text("\n".join(mc_lines) + "\n", encoding="utf-8")
    res_mc = _run_gpumd(gpumd_command, sub_mc)
    assert res_mc.returncode == 0, f"npt_mc failed:\n{res_mc.stdout}\n{res_mc.stderr}"

    _, rows = _parse_cluster_out(sub_mc / "cluster.out")
    frames = read(sub_mc / "traj.xyz", index=":")
    assert len(rows) == len(frames) == 5

    for row, frame in zip(rows, frames):
        _, n_sel, n_clust, s_max, s_num, s_wt, s_wt_excl, histo = row
        mask = np.isin(frame.get_chemical_symbols(), ["V", "W"])
        ref = (
            _ovito_cluster_reference(frame, rc, selected_mask=mask, histo_bins=6)
            if HAS_OVITO
            else _scipy_cluster_reference(frame, rc, selected_mask=mask, histo_bins=6)
        )
        assert (n_sel, n_clust, s_max, histo) == (ref[0], ref[1], ref[2], ref[6])
        assert s_num == pytest.approx(ref[3], abs=1e-5)
        assert s_wt == pytest.approx(ref[4], abs=1e-5)
        assert s_wt_excl == pytest.approx(ref[5], abs=1e-5)


INVALID_CLUSTER_CASES = [
    ("missing_args", "compute_cluster 10", "at least 2 parameters"),
    ("non_int_interval", "compute_cluster abc 3.0", "sampling interval for compute_cluster"),
    ("zero_interval", "compute_cluster 0 3.0", "should be positive"),
    ("interval_exceeds_steps", "compute_cluster 10 3.0", "should not exceed the number of MD steps"),
    ("non_real_rc", "compute_cluster 1 bad_rc", "radial cutoff for compute_cluster"),
    ("non_pos_rc", "compute_cluster 1 0.0", "radial cutoff for compute_cluster should be positive"),
    (
        "cutoff_equals_half_box",
        "compute_cluster 1 5.4",
        "The box has a thickness <= 2 cluster radial cutoffs in a periodic direction",
    ),
    (
        "cutoff_exceeds_half_box",
        "compute_cluster 1 6.1",
        "The box has a thickness <= 2 cluster radial cutoffs in a periodic direction",
    ),
    ("oversized_grid", "compute_cluster 1 1e-8", "cluster cell grid exceeds"),
    ("bad_min_size", "compute_cluster 1 2.5 min_size 0", "min_size for compute_cluster should be >= 1"),
    ("dup_min_size", "compute_cluster 1 2.5 min_size 2 min_size 3", "specified more than once"),
    ("bad_histo_zero", "compute_cluster 1 2.5 histo 0", "between 1 and 1024"),
    ("bad_histo_large", "compute_cluster 1 2.5 histo 2000", "between 1 and 1024"),
    ("dup_histo", "compute_cluster 1 2.5 histo 4 histo 5", "specified more than once"),
    ("empty_types", "compute_cluster 1 2.5 types min_size 2", "requires at least one symbol"),
    ("unknown_type", "compute_cluster 1 2.5 types Au", "not in the system"),
    ("unknown_option", "compute_cluster 1 2.5 bogus_opt", "Unrecognized argument"),
    (
        "duplicate_action",
        "compute_cluster 1 2.5\ncompute_cluster 1 2.5",
        "multiple compute_cluster keywords within one run",
    ),
]


@pytest.mark.parametrize(
    "cmd_block, expected_err",
    [c[1:] for c in INVALID_CLUSTER_CASES],
    ids=[c[0] for c in INVALID_CLUSTER_CASES],
)
def test_compute_cluster_invalid_inputs_rejected(tmp_path, gpumd_command, cmd_block, expected_err):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3)  # box = 10.8 A -> half box = 5.4 A
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", symbols=["Cu"], cutoff=2.5)
    run_in = "\n".join(
        [
            "potential lj.txt",
            "velocity 1.0",
            "time_step 1.0",
            "ensemble nve",
            cmd_block,
            "run 5",
        ]
    )
    (tmp_path / "run.in").write_text(run_in + "\n", encoding="utf-8")
    res = _run_gpumd(gpumd_command, tmp_path)
    out = res.stdout + res.stderr
    assert res.returncode != 0, f"Expected failure for `{cmd_block}`, but GPUMD succeeded!"
    assert expected_err in out, f"Expected {expected_err!r} in:\n{out}"
    assert not (tmp_path / "cluster.out").exists(), "cluster.out should not be created on error!"
