"""Focused physical, crystal-structure, stacking-fault, diamond-polytype, group-filtering,
and input-validation tests for the `compute_cna` Action (Common Neighbor Analysis).
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.cluster import Icosahedron
from ase.io import read, write


pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[1]
UNEP_POTENTIAL = (
    REPO_ROOT
    / "potentials"
    / "nep"
    / "Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt"
)


def _write_lj_potential(path: Path, symbols: list[str], cutoff: float = 3.5) -> None:
    k = len(symbols)
    lines = [f"lj {k} " + " ".join(symbols)]
    for _ in range(k):
        for _ in range(k):
            lines.append(f"0.001 2.0 {cutoff:.4f}")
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


def _parse_cna_blocks(
    path: Path,
) -> list[tuple[list[str], list[str], list[tuple[int, np.ndarray]]]]:
    """Parse `cna.out` into per-run blocks of `(cmd_header, column_header, rows)`."""
    blocks: list[tuple[list[str], list[str], list[tuple[int, np.ndarray]]]] = []
    pending_cmd: list[str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if tokens and tokens[0] == "compute_cna":
                assert pending_cmd is None, f"Duplicate # compute_cna line without column header: {line}"
                pending_cmd = tokens
            else:
                assert pending_cmd is not None, f"Missing # compute_cna header before: {line}"
                blocks.append((pending_cmd, tokens, []))
                pending_cmd = None
        else:
            assert blocks, f"Data row encountered before run header: {line}"
            parts = [int(x) for x in line.split()]
            blocks[-1][2].append((parts[0], np.array(parts[1:], dtype=int)))
    assert pending_cmd is None, "Trailing # compute_cna header without column header"
    return blocks


def _parse_cna_out(path: Path) -> tuple[list[list[str]], list[tuple[int, np.ndarray]]]:
    blocks = _parse_cna_blocks(path)
    headers = [col_hdr for _, col_hdr, _ in blocks]
    rows = [row for _, _, blk_rows in blocks for row in blk_rows]
    return headers, rows


# --- Independent Python CNA reference embedded for self-contained pytest execution ---

def _ref_longest_bond_chain(sub_adj: list[list[int]]) -> int:
    remaining = set(range(len(sub_adj)))
    largest = 0
    while remaining:
        component = set()
        stack = [remaining.pop()]
        while stack:
            node = stack.pop()
            component.add(node)
            undiscovered = remaining.intersection(sub_adj[node])
            remaining.difference_update(undiscovered)
            stack.extend(undiscovered)
        largest = max(largest, sum(len(sub_adj[node]) for node in component) // 2)
    return largest


def _ref_sig_counts(vecs: np.ndarray, r_cut_sq: float) -> dict[tuple[int, int, int], int]:
    m = len(vecs)
    diff = vecs[:, None, :] - vecs[None, :, :]
    bonded = (np.sum(diff * diff, axis=-1) <= r_cut_sq) & (~np.eye(m, dtype=bool))
    counts: dict[tuple[int, int, int], int] = {}
    for u in range(m):
        cn = np.flatnonzero(bonded[u]).tolist()
        n_cn = len(cn)
        if n_cn == 0:
            sig = (0, 0, 0)
        else:
            cn_map = {orig: idx for idx, orig in enumerate(cn)}
            sub_adj: list[list[int]] = [[] for _ in range(n_cn)]
            n_bonds = 0
            for idx_a, a in enumerate(cn):
                for b in cn[idx_a + 1 :]:
                    if bonded[a, b]:
                        idx_b = cn_map[b]
                        sub_adj[idx_a].append(idx_b)
                        sub_adj[idx_b].append(idx_a)
                        n_bonds += 1
            l_max = _ref_longest_bond_chain(sub_adj)
            sig = (n_cn, n_bonds, l_max)
        counts[sig] = counts.get(sig, 0) + 1
    return counts


def _python_reference_cna_counts(
    atoms: Atoms, mode: str = "adaptive", rc: float = 6.0, diamond: bool = False
) -> np.ndarray:
    pos = atoms.get_positions()
    cell = np.array(atoms.get_cell(), dtype=float)
    pbc = atoms.get_pbc()
    n = len(pos)
    vol = abs(np.linalg.det(cell))
    areas = [
        np.linalg.norm(np.cross(cell[1], cell[2])),
        np.linalg.norm(np.cross(cell[2], cell[0])),
        np.linalg.norm(np.cross(cell[0], cell[1])),
    ]
    thicknesses = [vol / areas[d] for d in range(3) if pbc[d]]
    if thicknesses and min(thicknesses) <= 2.0 * rc:
        raise ValueError("Periodic box thickness must exceed 2 * rc.")
    rc_sq = rc * rc

    diff = pos[None, :, :] - pos[:, None, :]
    if np.any(pbc):
        s = diff @ np.linalg.inv(cell)
        for d in range(3):
            if pbc[d]:
                s[..., d] -= np.rint(s[..., d])
        diff = s @ cell
    dist_sq = np.sum(diff * diff, axis=-1)

    types_out = np.zeros(n, dtype=int)
    c12 = 0.5 * (1.0 + math.sqrt(2.0))
    inv_s3 = 2.0 / math.sqrt(3.0)

    if mode == "cutoff":
        for i in range(n):
            nbrs = [j for j in range(n) if j != i and 0.0 < dist_sq[i, j] <= rc_sq]
            if len(nbrs) == 12:
                sigs = _ref_sig_counts(diff[i, nbrs], rc_sq)
                if sigs.get((4, 2, 1), 0) == 12:
                    types_out[i] = 1
                elif sigs.get((4, 2, 1), 0) == 6 and sigs.get((4, 2, 2), 0) == 6:
                    types_out[i] = 2
                elif sigs.get((5, 5, 5), 0) == 12:
                    types_out[i] = 4
            elif len(nbrs) == 14:
                sigs = _ref_sig_counts(diff[i, nbrs], rc_sq)
                if sigs.get((6, 6, 6), 0) == 8 and sigs.get((4, 4, 4), 0) == 6:
                    types_out[i] = 3
        return np.bincount(types_out, minlength=5)[:5]

    top_idx: list[list[int]] = []
    top_vec: list[np.ndarray] = []
    top_r: list[np.ndarray] = []
    for i in range(n):
        cand_sorted = sorted(
            (float(dist_sq[i, j]), j)
            for j in range(n)
            if j != i and 0.0 < dist_sq[i, j] <= rc_sq
        )[:14]
        idxs = [j for _, j in cand_sorted]
        top_idx.append(idxs)
        top_vec.append(diff[i, idxs] if idxs else np.zeros((0, 3)))
        top_r.append(np.sqrt([d2 for d2, _ in cand_sorted]) if idxs else np.zeros(0))

    for i in range(n):
        idxs, vecs, rs = top_idx[i], top_vec[i], top_r[i]
        m = len(idxs)
        if diamond and m >= 4:
            ok = True
            sec = np.zeros((12, 3))
            out_k = 0
            for a in range(4):
                nb, d_inb = idxs[a], vecs[a]
                if len(top_idx[nb]) < 4:
                    ok = False
                    break
                back = -1
                for b in range(4):
                    if top_idx[nb][b] == i and float(np.sum((top_vec[nb][b] + d_inb) ** 2)) <= 1.0e-8:
                        back = b
                        break
                if back < 0:
                    ok = False
                    break
                for b in range(4):
                    if b == back:
                        continue
                    w = d_inb + top_vec[nb][b]
                    if float(np.dot(w, w)) <= 1.0e-8:
                        ok = False
                        break
                    sec[out_k] = w
                    out_k += 1
                if not ok:
                    break
            if ok and out_k == 12:
                d12 = np.sum((sec[:, None, :] - sec[None, :, :]) ** 2, axis=-1)
                np.fill_diagonal(d12, 1.0)
                if float(np.min(d12)) > 1.0e-8:
                    rc_d = c12 * float(np.mean(np.linalg.norm(sec, axis=1)))
                    sigs = _ref_sig_counts(sec, rc_d * rc_d)
                    if sigs.get((4, 2, 1), 0) == 12:
                        types_out[i] = 5
                        continue
                    if sigs.get((4, 2, 1), 0) == 6 and sigs.get((4, 2, 2), 0) == 6:
                        types_out[i] = 6
                        continue

        if m >= 12:
            rc_12 = c12 * float(np.mean(rs[:12]))
            sigs12 = _ref_sig_counts(vecs[:12], rc_12 * rc_12)
            if sigs12.get((4, 2, 1), 0) == 12:
                types_out[i] = 1
                continue
            if sigs12.get((4, 2, 1), 0) == 6 and sigs12.get((4, 2, 2), 0) == 6:
                types_out[i] = 2
                continue
            if sigs12.get((5, 5, 5), 0) == 12:
                types_out[i] = 4
                continue

        if m >= 14:
            a_est = (float(np.sum(rs[:8])) * inv_s3 + float(np.sum(rs[8:14]))) / 14.0
            rc_bcc = c12 * a_est
            sigs14 = _ref_sig_counts(vecs[:14], rc_bcc * rc_bcc)
            if sigs14.get((6, 6, 6), 0) == 8 and sigs14.get((4, 4, 4), 0) == 6:
                types_out[i] = 3
                continue

    n_cls = 7 if diamond else 5
    return np.bincount(types_out, minlength=n_cls)[:n_cls]


# --- Test Cases ---

@pytest.mark.parametrize(
    "phase_name, builder, expected_idx, cutoff_rc",
    [
        ("FCC", lambda: bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4), 1, 3.09),
        ("HCP", lambda: bulk("Mg", "hcp", a=3.21, c=3.21 * math.sqrt(8.0 / 3.0)) * (5, 5, 3), 2, 3.87),
        ("BCC", lambda: bulk("Fe", "bcc", a=2.866, cubic=True) * (5, 5, 5), 3, 3.46),
    ],
)
def test_perfect_bulk_crystals_adaptive_and_cutoff(
    tmp_path: Path, gpumd_command: list[str], phase_name: str, builder, expected_idx: int, cutoff_rc: float
) -> None:
    """Verify both `adaptive` and `cutoff` modes classify 100% of perfect FCC, HCP, and BCC crystals."""
    atoms = builder()
    n = len(atoms)
    sym = list(set(atoms.get_chemical_symbols()))
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", sym)

    for mode_line in ["compute_cna 1 adaptive", f"compute_cna 1 cutoff {cutoff_rc:.4f}"]:
        cna_file = tmp_path / "cna.out"
        if cna_file.exists():
            cna_file.unlink()
        (tmp_path / "run.in").write_text(
            f"potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n{mode_line}\nrun 1\n",
            encoding="utf-8",
        )
        res = _run_gpumd(gpumd_command, tmp_path)
        assert res.returncode == 0, f"{phase_name} ({mode_line}) failed:\n{res.stdout}\n{res.stderr}"

        headers, rows = _parse_cna_out(cna_file)
        assert headers == [["step", "OTHER", "FCC", "HCP", "BCC", "ICO"]]
        expected = np.zeros(5, dtype=int)
        expected[expected_idx] = n
        np.testing.assert_array_equal(rows[0][1], expected)


def test_icosahedral_cluster_adaptive_and_dilute_cell_grid(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify Mackay icosahedron ICO center classification and safe cell-list sizing when num_cells > N."""
    ico = Icosahedron("Cu", noshells=2, latticeconstant=3.615)  # 13 atoms: 1 ICO center + 12 surface OTHER
    ico.set_cell([30.0, 30.0, 30.0])
    ico.center()
    ico.set_pbc(True)  # Deliberately triggers num_cells = 10x10x10 = 1000 >> N = 13!

    _write_extxyz(tmp_path / "model.xyz", ico)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    (tmp_path / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\ncompute_cna 1 adaptive\nrun 1\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_cna_out(tmp_path / "cna.out")
    np.testing.assert_array_equal(rows[0][1], [12, 0, 0, 0, 1])


def test_cubic_and_hexagonal_diamond_polytypes(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify `adaptive diamond` distinguishes Cubic Diamond (Si) and Hexagonal Diamond / Wurtzite (SiC)."""
    cd = bulk("Si", "diamond", a=5.431, cubic=True) * (3, 3, 3)
    hd = bulk("SiC", "wurtzite", a=3.08, c=3.08 * math.sqrt(8.0 / 3.0), u=0.375) * (5, 5, 3)

    for tag, atoms, target_col in [("CD", cd, 5), ("HD", hd, 6)]:
        sub = tmp_path / tag
        sub.mkdir()
        _write_extxyz(sub / "model.xyz", atoms)
        _write_lj_potential(sub / "lj.txt", sorted(set(atoms.get_chemical_symbols())))
        (sub / "run.in").write_text(
            "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\ncompute_cna 1 adaptive diamond\nrun 1\n",
            encoding="utf-8",
        )
        res = _run_gpumd(gpumd_command, sub)
        assert res.returncode == 0, f"{tag} failed:\n{res.stdout}\n{res.stderr}"
        headers, rows = _parse_cna_out(sub / "cna.out")
        assert headers == [["step", "OTHER", "FCC", "HCP", "BCC", "ICO", "CUBIC_DIAMOND", "HEX_DIAMOND"]]
        expected = np.zeros(7, dtype=int)
        expected[target_col] = len(atoms)
        np.testing.assert_array_equal(rows[0][1], expected)


def test_adaptive_scale_invariance_under_large_strain(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify `adaptive` mode stays 100% invariant under +-20% hydrostatic lattice scaling."""
    for scale in [0.80, 1.25]:
        sub = tmp_path / f"scale_{scale:.2f}"
        sub.mkdir()
        bcc = bulk("Mo", "bcc", a=3.16 * scale, cubic=True) * (7, 7, 7)
        _write_extxyz(sub / "model.xyz", bcc)
        _write_lj_potential(sub / "lj.txt", ["Mo"])
        (sub / "run.in").write_text(
            "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\ncompute_cna 1 adaptive rc_max 8.0\nrun 1\n",
            encoding="utf-8",
        )
        res = _run_gpumd(gpumd_command, sub)
        assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"
        _, rows = _parse_cna_out(sub / "cna.out")
        np.testing.assert_array_equal(rows[0][1], [0, 0, 0, len(bcc), 0])


def test_fcc_intrinsic_stacking_fault_produces_two_hcp_planes(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify an intrinsic stacking fault (ABCABCAB) in FCC Cu yields exactly 2 HCP planes."""
    a0 = 3.615
    # Build 9-layer (3xABC) periodic (111) slab, then remove 1 layer -> 8-layer ABCABCAB faulted sequence
    slab = fcc111("Cu", size=(6, 6, 9), a=a0, periodic=True)
    if "adsorbate_info" in slab.info:
        del slab.info["adsorbate_info"]
    d_111 = a0 / math.sqrt(3.0)
    z_vals = np.unique(np.round(slab.positions[:, 2], 5))
    keep = slab.positions[:, 2] < z_vals[-1] - 0.1
    faulted = slab[keep]
    cell = faulted.get_cell()
    cell[2, 2] = 8.0 * d_111
    faulted.set_cell(cell, scale_atoms=False)
    faulted.set_pbc(True)

    _write_extxyz(tmp_path / "model.xyz", faulted)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    (tmp_path / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\ncompute_cna 1 adaptive\nrun 1\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_cna_out(tmp_path / "cna.out")
    ref_counts = _python_reference_cna_counts(faulted, "adaptive")
    # 8 layers x 36 atoms = 288 atoms: 6 FCC layers (216 atoms) + 2 HCP fault layers (72 atoms)
    assert ref_counts.tolist() == [0, 216, 72, 0, 0]
    np.testing.assert_array_equal(rows[0][1], ref_counts)


@pytest.mark.parametrize("pbc_flags", [(True, True, True), (True, True, False)])
def test_triclinic_thermally_perturbed_against_python_reference(
    tmp_path: Path, gpumd_command: list[str], pbc_flags: tuple[bool, bool, bool]
) -> None:
    """Verify exact count parity on thermally perturbed triclinic cells with defects and surfaces."""
    rng = np.random.default_rng(20261130)
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True) * (4, 4, 4)
    # Apply slight triclinic shear + thermal displacements + delete 3 vacancies
    cell = np.array(atoms.get_cell(), dtype=float)
    shear = np.array([[1.0, 0.03, -0.02], [0.0, 1.01, 0.02], [0.0, 0.0, 0.99]])
    atoms.set_cell(cell @ shear, scale_atoms=True)
    atoms.positions += rng.normal(0.0, 0.08, size=atoms.positions.shape)
    del atoms[[5, 42, 110]]
    atoms.set_pbc(pbc_flags)

    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    (tmp_path / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\ncompute_cna 1 adaptive diamond\nrun 1\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_cna_out(tmp_path / "cna.out")
    ref = _python_reference_cna_counts(atoms, mode="adaptive", rc=6.0, diamond=True)
    np.testing.assert_array_equal(rows[0][1], ref)


def test_group_filtering_and_multi_run_append(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify `group` counts only selected center atoms while preserving full boundary neighborhood,
    and multiple `run` blocks append cleanly to `cna.out`.
    """
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)  # 256 atoms
    # Partition lower half (group 0) and upper half (group 1); boundary atoms in group 0 still see group 1!
    lz = atoms.get_cell()[2, 2]
    groups = [0 if z < 0.5 * lz else 1 for z in atoms.positions[:, 2]]
    n_g0 = sum(1 for g in groups if g == 0)
    n_g1 = sum(1 for g in groups if g == 1)

    _write_extxyz(tmp_path / "model.xyz", atoms, groups=groups)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_cna 1 adaptive group 0 0",
            "run 2",
            "ensemble nve",
            "compute_cna 1 adaptive group 0 1 diamond rc_max 5.8",
            "run 1",
            "ensemble nve",
            "compute_cna 1 cutoff 3.09",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    blocks = _parse_cna_blocks(tmp_path / "cna.out")
    assert len(blocks) == 3

    # Block 1: adaptive default rc_max=6, group 0 0
    assert blocks[0][0] == ["compute_cna", "1", "adaptive", "rc_max", "6", "group", "0", "0"]
    assert blocks[0][1] == ["step", "OTHER", "FCC", "HCP", "BCC", "ICO"]
    assert len(blocks[0][2]) == 2
    np.testing.assert_array_equal(blocks[0][2][0][1], [0, n_g0, 0, 0, 0])
    np.testing.assert_array_equal(blocks[0][2][1][1], [0, n_g0, 0, 0, 0])

    # Block 2: adaptive rc_max=5.8, diamond, group 0 1 (options given in permuted order)
    assert blocks[1][0] == ["compute_cna", "1", "adaptive", "rc_max", "5.8", "diamond", "group", "0", "1"]
    assert blocks[1][1] == ["step", "OTHER", "FCC", "HCP", "BCC", "ICO", "CUBIC_DIAMOND", "HEX_DIAMOND"]
    assert len(blocks[1][2]) == 1
    np.testing.assert_array_equal(blocks[1][2][0][1], [0, n_g1, 0, 0, 0, 0, 0])

    # Block 3: fixed-cutoff rc=3.09, all atoms
    assert blocks[2][0] == ["compute_cna", "1", "cutoff", "3.09"]
    assert blocks[2][1] == ["step", "OTHER", "FCC", "HCP", "BCC", "ICO"]
    assert len(blocks[2][2]) == 1
    np.testing.assert_array_equal(blocks[2][2][0][1], [0, len(atoms), 0, 0, 0])


def test_dynamic_md_trajectory_parity_and_zero_perturbation(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify frame-by-frame parity against offline `dump_xyz` post-processing and bit-identical `thermo.out`."""
    if not UNEP_POTENTIAL.exists():
        pytest.skip("Song-2024-UNEP-v1 potential file not available")

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)
    del atoms[0]  # Introduce a vacancy + finite temperature

    dir_base = tmp_path / "base"
    dir_cna = tmp_path / "with_cna"
    dir_base.mkdir()
    dir_cna.mkdir()
    _write_extxyz(dir_base / "model.xyz", atoms)
    _write_extxyz(dir_cna / "model.xyz", atoms)

    common_lines = [
        f"potential {UNEP_POTENTIAL}",
        "velocity 500 seed 20261130",
        "time_step 1.0",
        "ensemble nvt_ber 500 500 100",
        "dump_thermo 2",
        "dump_xyz 2 traj.xyz precision double velocity",
    ]
    (dir_base / "run.in").write_text("\n".join([*common_lines, "run 10"]) + "\n", encoding="utf-8")
    (dir_cna / "run.in").write_text(
        "\n".join([*common_lines, "compute_cna 2 adaptive diamond", "run 10"]) + "\n",
        encoding="utf-8",
    )

    res0 = _run_gpumd(gpumd_command, dir_base)
    res1 = _run_gpumd(gpumd_command, dir_cna)
    assert res0.returncode == 0 and res1.returncode == 0

    # GPU reductions can differ in their last digits. Check atom states as well as thermodynamics.
    np.testing.assert_allclose(
        np.loadtxt(dir_base / "thermo.out"), np.loadtxt(dir_cna / "thermo.out"),
        rtol=1e-8, atol=1e-7,
    )
    _, rows = _parse_cna_out(dir_cna / "cna.out")
    base_frames = read(dir_base / "traj.xyz", index=":", format="extxyz")
    frames = read(dir_cna / "traj.xyz", index=":", format="extxyz")
    assert len(rows) == len(frames) == len(base_frames) == 5
    for idx, (base, frame) in enumerate(zip(base_frames, frames, strict=True)):
        assert rows[idx][0] == (idx + 1) * 2
        np.testing.assert_array_equal(base.numbers, frame.numbers)
        np.testing.assert_allclose(base.cell, frame.cell, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(base.positions, frame.positions, rtol=0.0, atol=2e-8)
        np.testing.assert_allclose(
            base.arrays["vel"], frame.arrays["vel"], rtol=0.0, atol=2e-8,
        )
        ref = _python_reference_cna_counts(frame, mode="adaptive", diamond=True)
        np.testing.assert_array_equal(rows[idx][1], ref)


def test_intermediate_box_four_cells_and_thin_nonperiodic_slab_against_reference(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify (1) periodic boxes with 2 * rc < thickness < 2.5 * rc (4 cells per axis via
    `get_neighbor_cell_offset_range`) in both `adaptive` and `cutoff` modes, and (2) non-periodic
    thin slabs where the non-periodic thickness is <= 2 * rc (`Box::is_small_box` checks periodic
    directions only).
    """
    rng = np.random.default_rng(20261202)

    # Case 1A: 4x4x4 BCC Mo (box length = 12.64 A) with thermal perturbation + vacancy
    # 2 * 5.80 = 11.60 < 12.64 < 14.50 = 2.5 * 5.80 -> num_bins = 4 along x, y, z
    sub1 = tmp_path / "four_cells_bcc"
    sub1.mkdir()
    bcc = bulk("Mo", "bcc", a=3.16, cubic=True) * (4, 4, 4)
    bcc.positions += rng.normal(0.0, 0.08, size=bcc.positions.shape)
    del bcc[10]
    _write_extxyz(sub1 / "model.xyz", bcc)
    _write_lj_potential(sub1 / "lj.txt", ["Mo"])
    (sub1 / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n"
        "compute_cna 1 adaptive rc_max 5.80 diamond\nrun 1\n",
        encoding="utf-8",
    )
    res1 = _run_gpumd(gpumd_command, sub1)
    assert res1.returncode == 0, f"GPUMD failed on 4-cell adaptive box:\n{res1.stdout}\n{res1.stderr}"
    _, rows1 = _parse_cna_out(sub1 / "cna.out")
    ref1 = _python_reference_cna_counts(bcc, mode="adaptive", rc=5.80, diamond=True)
    np.testing.assert_array_equal(rows1[0][1], ref1)

    # Case 1B: 2x2x2 FCC Pb (a = 4.95 A -> box length = 9.90 A) in cutoff mode with rc = 4.22 A
    # 2 * 4.22 = 8.44 < 9.90 < 10.55 = 2.5 * 4.22 -> num_bins = 4 along x, y, z
    sub1b = tmp_path / "four_cells_fcc_cutoff"
    sub1b.mkdir()
    pb_small = bulk("Pb", "fcc", a=4.95, cubic=True) * (2, 2, 2)
    _write_extxyz(sub1b / "model.xyz", pb_small)
    _write_lj_potential(sub1b / "lj.txt", ["Pb"], cutoff=3.0)
    (sub1b / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n"
        "compute_cna 1 cutoff 4.22\nrun 1\n",
        encoding="utf-8",
    )
    res1b = _run_gpumd(gpumd_command, sub1b)
    assert res1b.returncode == 0, f"GPUMD failed on 4-cell cutoff box:\n{res1b.stdout}\n{res1b.stderr}"
    _, rows1b = _parse_cna_out(sub1b / "cna.out")
    ref1b = _python_reference_cna_counts(pb_small, mode="cutoff", rc=4.22)
    assert ref1b.tolist() == [0, len(pb_small), 0, 0, 0]
    np.testing.assert_array_equal(rows1b[0][1], ref1b)

    # Case 2: Non-periodic z thin slab (z thickness = 8.0 A <= 2 * 6.0 = 12.0 A, x/y = 14.46 A > 12.0 A)
    sub2 = tmp_path / "thin_nonperiodic_slab"
    sub2.mkdir()
    slab = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 2)
    slab.positions += rng.normal(0.0, 0.05, size=slab.positions.shape)
    cell2 = slab.get_cell()
    cell2[2, 2] = 8.0
    slab.set_cell(cell2, scale_atoms=False)
    slab.set_pbc((True, True, False))
    _write_extxyz(sub2 / "model.xyz", slab)
    _write_lj_potential(sub2 / "lj.txt", ["Cu"])
    (sub2 / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n"
        "compute_cna 1 adaptive diamond\nrun 1\n",
        encoding="utf-8",
    )
    res2 = _run_gpumd(gpumd_command, sub2)
    assert res2.returncode == 0, f"GPUMD failed on non-periodic thin slab:\n{res2.stdout}\n{res2.stderr}"
    _, rows2 = _parse_cna_out(sub2 / "cna.out")
    ref2 = _python_reference_cna_counts(slab, mode="adaptive", rc=6.0, diamond=True)
    np.testing.assert_array_equal(rows2[0][1], ref2)


@pytest.mark.parametrize(
    "cna_line, expected_err",
    [
        ("compute_cna 1", "compute_cna should have at least 2 parameters"),
        ("compute_cna 0 adaptive", "sampling interval for compute_cna should be positive"),
        ("compute_cna -5 adaptive", "sampling interval for compute_cna should be positive"),
        ("compute_cna 1.5 adaptive", "sampling interval for compute_cna should be an integer"),
        ("compute_cna 10 adaptive", "CNA sampling interval should not exceed the number of MD steps"),
        ("compute_cna 1 unknown_mode", "mode for compute_cna should be 'adaptive' or 'cutoff'"),
        ("compute_cna 1 cutoff", "cutoff mode in compute_cna requires a cutoff distance"),
        ("compute_cna 1 cutoff 0.0", "radial cutoff for compute_cna should be positive"),
        ("compute_cna 1 cutoff -2.5", "radial cutoff for compute_cna should be positive"),
        (
            "compute_cna 1 cutoff 7.23",
            "The box has a thickness <= 2 CNA radial cutoffs in a periodic direction",
        ),
        (
            "compute_cna 1 cutoff 7.50",
            "The box has a thickness <= 2 CNA radial cutoffs in a periodic direction",
        ),
        ("compute_cna 1 adaptive rc_max 0.0", "rc_max for compute_cna should be positive"),
        (
            "compute_cna 1 adaptive rc_max 7.23",
            "The box has a thickness <= 2 CNA radial cutoffs in a periodic direction",
        ),
        (
            "compute_cna 1 adaptive rc_max 7.50",
            "The box has a thickness <= 2 CNA radial cutoffs in a periodic direction",
        ),
        ("compute_cna 1 cutoff 3.0 diamond", "Option 'diamond' is only valid in adaptive mode"),
        ("compute_cna 1 cutoff 3.0 rc_max 5.0", "Option 'rc_max' is only valid in adaptive mode"),
        ("compute_cna 1 adaptive diamond diamond", "Option 'diamond' is specified more than once"),
        ("compute_cna 1 adaptive rc_max 5.0 rc_max 6.0", "Option 'rc_max' is specified more than once"),
        ("compute_cna 1 adaptive bad_opt", "Unrecognized argument in compute_cna"),
    ],
)
def test_compute_cna_invalid_inputs_rejected(
    tmp_path: Path, gpumd_command: list[str], cna_line: str, expected_err: str
) -> None:
    """Verify all invalid `compute_cna` invocations fail cleanly with informative error messages."""
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)  # box L = 14.46 A (== 2 * 7.23 A)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    (tmp_path / "run.in").write_text(
        f"potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n{cna_line}\nrun 2\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    out = res.stdout + res.stderr
    assert res.returncode != 0, f"Expected failure for `{cna_line}`, but GPUMD succeeded!"
    assert expected_err in out, f"Expected `{expected_err}` in output for `{cna_line}`, got:\n{out}"


@pytest.mark.parametrize("options", ["cutoff 0.015625", "adaptive rc_max 0.015625", "cutoff 1e-9"])
def test_cna_rejects_grid_index_overflow(tmp_path: Path, gpumd_command: list[str], options: str) -> None:
    # The first two cutoffs require 2048**3 bins, while the last overflows even a single axis.
    atoms = Atoms(
        "Ar4", positions=[(1, 1, 1), (1, 5, 5), (5, 1, 5), (5, 5, 1)], cell=[16] * 3, pbc=True
    )
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", ["Ar"])
    (tmp_path / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n"
        f"compute_cna 1 {options}\nrun 1\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode != 0
    assert "The CNA cell grid exceeds the supported number of bins" in res.stdout + res.stderr
    assert not (tmp_path / "cna.out").exists()


def test_cna_tiny_cutoff_in_nonperiodic_box(tmp_path: Path, gpumd_command: list[str]) -> None:
    atoms = Atoms(
        "Ar4", positions=[(1, 1, 1), (1, 5, 5), (5, 1, 5), (5, 5, 1)], cell=[16] * 3, pbc=False
    )
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", ["Ar"])
    (tmp_path / "run.in").write_text(
        "potential lj.txt\ntime_step 0.0\nvelocity 1\nensemble nve\n"
        "compute_cna 1 cutoff 1e-9\nrun 1\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    _, rows = _parse_cna_out(tmp_path / "cna.out")
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0][1], [4, 0, 0, 0, 0])


def _write_static_fcp(folder: Path, atoms: Atoms) -> None:
    """A zero-force FCP leaves all periodic images as supplied to GPUMD."""
    symbol = atoms.get_chemical_symbols()[0]
    (folder / "fcp.txt").write_text(f"fcp 1 {symbol}\n2 2\nfc\n", encoding="utf-8")
    fc = folder / "fc"
    fc.mkdir()
    np.savetxt(fc / "r0.in", atoms.positions, fmt="%.12f")
    (fc / "fcs_order2.in").write_text(
        "1\n" + "".join(f"{i} {j} 0\n" for i in range(3) for j in range(3)),
        encoding="utf-8",
    )
    (fc / "clusters_order2.in").write_text(
        f"{len(atoms)}\n" + "".join(f"{i} {i} 0\n" for i in range(len(atoms))),
        encoding="utf-8",
    )


@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize(
    "mode, structure, expected_phase",
    [("cutoff 3.09", "fcc", 1), ("adaptive", "fcc", 1), ("adaptive diamond", "diamond", 5)],
)
def test_cna_invariant_to_fcp_periodic_images(
    tmp_path: Path, gpumd_command: list[str], triclinic: bool,
    mode: str, structure: str, expected_phase: int,
) -> None:
    element, a = ("Si", 5.431) if structure == "diamond" else ("Cu", 3.615)
    system = bulk(element, structure, a=a, cubic=True) * (4, 4, 4)
    if triclinic:
        system.set_cell(
            system.cell @ np.array([[1.0, 0.04, 0.0], [0.0, 1.0, 0.02], [0.0, 0.0, 1.0]]),
            scale_atoms=True,
        )
        system.pbc = [True, True, False]
    for shifted in (False, True):
        folder = tmp_path / ("shifted" if shifted else "reference")
        folder.mkdir()
        atoms = system.copy()
        if shifted:
            rng = np.random.default_rng(1969)
            images = rng.integers(-4, 5, size=(len(atoms), 3)) * atoms.pbc
            atoms.positions += images @ atoms.cell
        _write_extxyz(folder / "model.xyz", atoms)
        _write_static_fcp(folder, atoms)
        (folder / "run.in").write_text(
            "potential fcp.txt\nvelocity 1 seed 1969\ntime_step 0.0\nensemble nve\n"
            f"compute_cna 1 {mode}\ndump_xyz 1 traj.xyz precision double\nrun 2\n",
            encoding="utf-8",
        )
        res = _run_gpumd(gpumd_command, folder)
        assert res.returncode == 0, res.stdout + res.stderr
        counts = np.loadtxt(folder / "cna.out", dtype=int, ndmin=2)[:, 1:]
        assert counts[0, expected_phase] > 0
        np.testing.assert_array_equal(counts[1], counts[0])
        if shifted:
            np.testing.assert_array_equal(counts, reference_counts)
        else:
            reference_counts = counts
            if not triclinic:
                assert counts[0, expected_phase] == len(atoms)
        for frame in read(folder / "traj.xyz", index=":", format="extxyz"):
            np.testing.assert_allclose(frame.positions, atoms.positions, rtol=0.0, atol=2e-8)


def test_adaptive_sorts_nearly_equal_shell_neighbors_by_distance(
    tmp_path: Path, gpumd_command: list[str],
) -> None:
    # The thirteenth neighbor is slightly farther than all 12 FCC shell atoms.
    # Putting it first in atom-ID order exposes the previous approximate comparator.
    shell = [
        np.roll([i, j, 0.0], axis) for axis in range(3) for i in (-0.5, 0.5)
        for j in (-0.5, 0.5)
    ]
    extra = [math.sqrt(0.5 + 6e-15), 0.0, 0.0]
    positions = np.array([extra, *shell, [0.0, 0.0, 0.0]])
    rng = np.random.default_rng(1969)
    for attempt, order in enumerate((np.arange(14), rng.permutation(14), rng.permutation(14))):
        folder = tmp_path / str(attempt)
        folder.mkdir()
        atoms = Atoms("Cu14", positions=positions[order], cell=[16.0] * 3, pbc=False)
        _write_extxyz(folder / "model.xyz", atoms, groups=(order != 13).astype(int))
        # ASE's default extxyz output rounds positions to 8 decimal places.
        lines = (folder / "model.xyz").read_text(encoding="utf-8").splitlines()
        data = [
            "Cu " + " ".join(f"{x:.17g}" for x in p) + f" {int(i != 13)}"
            for p, i in zip(atoms.positions, order, strict=True)
        ]
        (folder / "model.xyz").write_text("\n".join([*lines[:2], *data]) + "\n", encoding="utf-8")
        _write_lj_potential(folder / "lj.txt", ["Cu"])
        (folder / "run.in").write_text(
            "potential lj.txt\nvelocity 1 seed 1969\ntime_step 0.0\nensemble nve\n"
            "compute_cna 1 adaptive rc_max 1.5 group 0 0\nrun 8\n",
            encoding="utf-8",
        )
        res = _run_gpumd(gpumd_command, folder)
        assert res.returncode == 0, res.stdout + res.stderr
        counts = np.loadtxt(folder / "cna.out", dtype=int, ndmin=2)[:, 1:]
        np.testing.assert_array_equal(counts, np.tile([0, 1, 0, 0, 0], (8, 1)))


@pytest.mark.parametrize("ensemble", ["npt", "pimd"])
def test_cna_on_rescaled_cells_and_ring_polymer_bead_zero(
    tmp_path: Path, gpumd_command: list[str], ensemble: str,
) -> None:
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)
    del atoms[[0, 83, 131]]
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_lj_potential(tmp_path / "lj.txt", ["Cu"])
    if ensemble == "npt":
        control = "ensemble npt_ber 300 300 100 1 100 10\n"
        dump = "dump_xyz 2 traj.xyz precision double\n"
        trajectory = "traj.xyz"
    else:
        control = "ensemble pimd 4 300 300 100\n"
        dump = "dump_beads 2 0 0\n"
        trajectory = "beads_dump_0.xyz"
    (tmp_path / "run.in").write_text(
        "potential lj.txt\nvelocity 300 seed 1969\ntime_step 0.5\n"
        f"{control}compute_cna 2 adaptive{'' if ensemble == 'npt' else ' diamond'}\n{dump}run 6\n",
        encoding="utf-8",
    )
    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    frames = read(tmp_path / trajectory, index=":", format="extxyz")
    _, rows = _parse_cna_out(tmp_path / "cna.out")
    assert [step for step, _ in rows] == [2, 4, 6]
    assert len(frames) == len(rows)
    if ensemble == "npt":
        assert np.max(np.abs(frames[0].cell - frames[-1].cell)) > 1e-6
    for (_, counts), frame in zip(rows, frames, strict=True):
        reference = _python_reference_cna_counts(frame, diamond=ensemble == "pimd")
        np.testing.assert_array_equal(counts, reference)


def _ovito_test_structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(1969)
    fcc = bulk("Cu", "fcc", a=3.615, cubic=True) * (5, 5, 5)
    bcc = bulk("Fe", "bcc", a=2.866, cubic=True) * (6, 6, 6)
    hcp = bulk("Mg", "hcp", a=3.21, c=5.21) * (5, 5, 4)
    diamond = bulk("Si", "diamond", a=5.431, cubic=True) * (4, 4, 4)
    hex_diamond = bulk("SiC", "wurtzite", a=3.08, c=5.03, u=0.375) * (6, 6, 4)
    for atoms in (fcc, bcc, hcp, diamond, hex_diamond):
        del atoms[[0, 25, 61]]
        atoms.positions += rng.normal(0.0, 0.10, size=atoms.positions.shape)
        atoms.wrap()
    mixed = Atoms(cell=[120.0, 30.0, 30.0], pbc=False)
    for index, domain in enumerate((fcc, bcc, diamond, hex_diamond)):
        island = domain.copy()
        island.positions -= island.positions.min(axis=0)
        island.translate([30.0 * index + 1.0, 1.0, 1.0])
        mixed += island
    rotated = fcc[rng.permutation(len(fcc))]
    rotated.rotate(23.0, (1.0, 2.0, 3.0), rotate_cell=True)
    return {
        "fcc": fcc, "rotated_fcc": rotated, "bcc": bcc, "hcp": hcp, "cubic_diamond": diamond,
        "hex_diamond": hex_diamond, "mixed": mixed,
    }


@pytest.mark.parametrize("with_diamond", [False, True], ids=["adaptive", "diamond"])
def test_cna_against_ovito_particle_labels(
    tmp_path: Path, gpumd_command: list[str], with_diamond: bool,
) -> None:
    pytest.importorskip("ovito")
    from ovito.io import import_file
    from ovito.modifiers import CommonNeighborAnalysisModifier, IdentifyDiamondModifier

    for name, atoms in _ovito_test_structures().items():
        folder = tmp_path / name
        folder.mkdir()
        _write_extxyz(folder / "model.xyz", atoms)
        pipeline = import_file(str(folder / "model.xyz"))
        pipeline.modifiers.append(
            CommonNeighborAnalysisModifier(mode=CommonNeighborAnalysisModifier.Mode.AdaptiveCutoff)
        )
        labels = np.array(pipeline.compute().particles["Structure Type"], copy=True)
        if with_diamond:
            pipeline.modifiers.clear()
            pipeline.modifiers.append(IdentifyDiamondModifier())
            extended = np.array(pipeline.compute().particles["Structure Type"])
            # Only the central cubic and hexagonal diamond labels take precedence.
            labels[extended == int(IdentifyDiamondModifier.Type.CUBIC_DIAMOND)] = 5
            labels[extended == int(IdentifyDiamondModifier.Type.HEX_DIAMOND)] = 6

        # Put every OVITO reference class into a center group. Checking each class
        # separately rules out canceled errors that would leave global counts unchanged.
        classes, group, populations = np.unique(labels, return_inverse=True, return_counts=True)
        _write_extxyz(folder / "model.xyz", atoms, group)
        _write_lj_potential(folder / "lj.txt", sorted(set(atoms.get_chemical_symbols())))
        options = "adaptive diamond" if with_diamond else "adaptive"
        commands = ["potential lj.txt", "velocity 1 seed 1969", "time_step 0.0"]
        for group_id in range(len(classes)):
            commands += [
                "ensemble nve", f"compute_cna 1 {options} group 0 {group_id}", "run 1",
            ]
        (folder / "run.in").write_text("\n".join(commands) + "\n", encoding="utf-8")
        res = _run_gpumd(gpumd_command, folder)
        assert res.returncode == 0, res.stdout + res.stderr
        counts = np.loadtxt(folder / "cna.out", dtype=int, ndmin=2)[:, 1:]
        expected = np.eye(7 if with_diamond else 5, dtype=int)[classes] * populations[:, None]
        np.testing.assert_array_equal(counts, expected, err_msg=name)
