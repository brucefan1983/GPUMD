"""Focused physical, numerical, variable-composition (SGC/VCSGC), and input-validation
tests for the `compute_sro` Action (multi-shell Warren-Cowley chemical short-range order).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list


pytestmark = pytest.mark.fast

REPO_ROOT = Path(__file__).resolve().parents[2]
LJ_POTENTIAL = REPO_ROOT / "potentials" / "lj" / "Ar_10A.txt"
UNEP_POTENTIAL = (
    REPO_ROOT
    / "potentials"
    / "nep"
    / "Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt"
)


def _write_multi_lj_potential(path: Path, symbols: list[str], cutoff: float = 4.0) -> None:
    """Write a minimal multi-species Lennard-Jones potential file for fast structural tests."""
    k = len(symbols)
    lines = [f"lj {k} " + " ".join(symbols)]
    for _ in range(k):
        for _ in range(k):
            lines.append(f"0.001 2.0 {cutoff:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_extxyz(path: Path, atoms: Atoms) -> None:
    write(path, atoms, format="extxyz")


def _run_gpumd(gpumd_command: list[str], workdir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        gpumd_command,
        cwd=workdir,
         stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


def _parse_sro_blocks(
    path: Path,
) -> list[tuple[list[float], list[str], list[tuple[int, int, np.ndarray]]]]:
    """Parse `sro.out` into per-run blocks of `(cutoffs, column_header, rows)`."""
    blocks: list[tuple[list[float], list[str], list[tuple[int, int, np.ndarray]]]] = []
    pending_cutoffs: list[float] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if tokens and tokens[0] == "cutoffs":
                assert pending_cutoffs is None, f"Duplicate # cutoffs line without column header: {line}"
                pending_cutoffs = [float(x) for x in tokens[1:]]
                assert len(pending_cutoffs) >= 1
            else:
                assert pending_cutoffs is not None, f"Missing # cutoffs header before: {line}"
                blocks.append((pending_cutoffs, tokens, []))
                pending_cutoffs = None
        else:
            assert blocks, f"Data row encountered before run header: {line}"
            parts = line.split()
            step = int(parts[0])
            shell = int(parts[1])
            vals = np.array([np.nan if x.lower() == "nan" else float(x) for x in parts[2:]], dtype=float)
            blocks[-1][2].append((step, shell, vals))
    assert pending_cutoffs is None, "Trailing # cutoffs header without column header"
    return blocks


def _parse_sro_out(path: Path) -> tuple[list[list[str]], list[tuple[int, int, np.ndarray]]]:
    blocks = _parse_sro_blocks(path)
    headers = [col_hdr for _, col_hdr, _ in blocks]
    rows = [row for _, _, blk_rows in blocks for row in blk_rows]
    return headers, rows


def _ase_reference_sro(atoms: Atoms, species_order: list[str], cutoffs: list[float]) -> np.ndarray:
    """Independent reference calculation of multi-shell Warren-Cowley SRO using ASE neighbor_list."""
    n_atoms = len(atoms)
    k_spec = len(species_order)
    m_shells = len(cutoffs)
    sp_to_idx = {sp: idx for idx, sp in enumerate(species_order)}

    symbols = atoms.get_chemical_symbols()
    types = np.array([sp_to_idx[s] for s in symbols], dtype=int)
    counts = np.bincount(types, minlength=k_spec).astype(float)
    c_inst = counts / float(n_atoms)

    idx_i, idx_j, dists = neighbor_list("ijd", atoms, float(cutoffs[-1]))
    alpha = np.full((m_shells, k_spec * k_spec), np.nan, dtype=float)

    lower = 0.0
    for s, upper in enumerate(cutoffs):
        mask = (dists > lower) & (dists <= upper)
        pair_counts = np.zeros((k_spec, k_spec), dtype=np.int64)
        np.add.at(pair_counts, (types[idx_i[mask]], types[idx_j[mask]]), 1)
        lower = upper

        for a in range(k_spec):
            z_a = pair_counts[a].sum()
            if counts[a] <= 0 or z_a == 0:
                continue
            for b in range(k_spec):
                if c_inst[b] > 0.0:
                    p_ab = pair_counts[a, b] / float(z_a)
                    alpha[s, a * k_spec + b] = 1.0 - p_ab / c_inst[b]
    return alpha


def test_b2_analytic_two_shells(tmp_path: Path, gpumd_command: list[str]) -> None:
    """Verify 1NN and 2NN SRO against exact analytic values (+1 and -1) on a perfect B2 supercell."""
    nx, ny, nz = 4, 4, 4
    a0 = 3.16
    positions = []
    symbols = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                positions.append(np.array([ix, iy, iz], dtype=float) * a0)
                symbols.append("Mo")
                positions.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
                symbols.append("Ta")

    atoms = Atoms(symbols=symbols, positions=positions, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", ["Mo", "Ta"])

    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 2.95 3.80",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    headers, rows = _parse_sro_out(tmp_path / "sro.out")
    assert headers == [["step", "shell", "Mo-Mo", "Mo-Ta", "Ta-Mo", "Ta-Ta"]]
    assert len(rows) == 2

    # Shell 1 (1NN): every Mo has 8 Ta neighbors; every Ta has 8 Mo neighbors
    assert rows[0][0] == 1 and rows[0][1] == 1
    np.testing.assert_allclose(rows[0][2], [1.0, -1.0, -1.0, 1.0], atol=1e-5)

    # Shell 2 (2NN): every Mo has 6 Mo neighbors; every Ta has 6 Ta neighbors
    assert rows[1][0] == 1 and rows[1][1] == 2
    np.testing.assert_allclose(rows[1][2], [-1.0, 1.0, 1.0, -1.0], atol=1e-5)


def test_l12_analytic_three_shells(tmp_path: Path, gpumd_command: list[str]) -> None:
    """Verify 3-shell SRO against exact analytic values (+1, -1/3, +1/9, -3) on an L1_2 (A3B) supercell."""
    nx, ny, nz = 4, 4, 4
    a0 = 3.75
    basis = [
        ("Au", [0.0, 0.0, 0.0]),
        ("Cu", [0.0, 0.5, 0.5]),
        ("Cu", [0.5, 0.0, 0.5]),
        ("Cu", [0.5, 0.5, 0.0]),
    ]
    positions = []
    symbols = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for sym, b in basis:
                    positions.append((np.array([ix, iy, iz], dtype=float) + np.array(b)) * a0)
                    symbols.append(sym)

    atoms = Atoms(symbols=symbols, positions=positions, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", ["Cu", "Au"])

    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 3.10 4.10 5.00",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    headers, rows = _parse_sro_out(tmp_path / "sro.out")
    assert headers == [["step", "shell", "Cu-Cu", "Cu-Au", "Au-Cu", "Au-Au"]]
    assert len(rows) == 3

    # Order: Cu-Cu, Cu-Au, Au-Cu, Au-Au (c_Cu = 0.75, c_Au = 0.25)
    # 1NN (Z=12): Cu has (8 Cu, 4 Au) -> P_CuCu=2/3, P_CuAu=1/3; Au has (12 Cu, 0 Au)
    np.testing.assert_allclose(rows[0][2], [1.0 / 9.0, -1.0 / 3.0, -1.0 / 3.0, 1.0], atol=1e-5)
    # 2NN (Z=6): pure sublattice (P_CuCu=1, P_AuAu=1) -> alpha_CuCu=-1/3, alpha_AuAu=-3
    np.testing.assert_allclose(rows[1][2], [-1.0 / 3.0, 1.0, 1.0, -3.0], atol=1e-5)
    # 3NN (Z=24): Cu has (16 Cu, 8 Au), Au has (24 Cu, 0 Au) -> same ratios as 1NN
    np.testing.assert_allclose(rows[2][2], [1.0 / 9.0, -1.0 / 3.0, -1.0 / 3.0, 1.0], atol=1e-5)


def test_ternary_l21_heusler_analytic_and_sum_rule(tmp_path: Path, gpumd_command: list[str]) -> None:
    """Verify 3-component unequal-composition L2_1 Heusler (A2BC) analytic SRO and sum rule."""
    nx, ny, nz = 3, 3, 3
    a0 = 6.00  # L2_1 conventional cell with 16 atoms (8 A, 4 B, 4 C); 1NN = sqrt(3)/4 * a0 = 2.598 A, 2NN = 3.00 A
    positions = []
    symbols = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for sx in range(2):
                    for sy in range(2):
                        for sz in range(2):
                            base = np.array([ix + 0.5 * sx, iy + 0.5 * sy, iz + 0.5 * sz], dtype=float) * a0
                            # Corner of octant: A
                            positions.append(base)
                            symbols.append("Cu")
                            # Body center of octant: alternates B and C by parity of (sx + sy + sz)
                            center = base + 0.25 * a0
                            positions.append(center)
                            symbols.append("Al" if (sx + sy + sz) % 2 == 0 else "Mn")

    atoms = Atoms(symbols=symbols, positions=positions, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", ["Cu", "Al", "Mn"])

    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 2.80 3.40",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_sro_out(tmp_path / "sro.out")
    ref = _ase_reference_sro(atoms, ["Cu", "Al", "Mn"], [2.80, 3.40])
    np.testing.assert_allclose(rows[0][2], ref[0], atol=1e-5)
    np.testing.assert_allclose(rows[1][2], ref[1], atol=1e-5)

    # Verify weighted sum rule sum_b c_b * alpha_ab == 0 for each center species
    c = np.array([0.5, 0.25, 0.25])
    for s in range(2):
        mat = rows[s][2].reshape(3, 3)
        np.testing.assert_allclose(mat @ c, np.zeros(3), atol=1e-5)


@pytest.mark.parametrize("pbc_flags", [(True, True, True), (True, True, False)])
def test_triclinic_distorted_4element_against_ase_reference(
    tmp_path: Path, gpumd_command: list[str], pbc_flags: tuple[bool, bool, bool]
) -> None:
    """Verify multi-shell SRO on a thermally distorted 4-element triclinic cell against ASE."""
    rng = np.random.default_rng(20261130)
    nx, ny, nz = 5, 5, 5
    a0 = 3.20
    # Non-orthogonal triclinic cell matrix
    cell = np.array([
        [nx * a0, 0.0, 0.0],
        [0.18 * nx * a0, ny * a0, 0.0],
        [0.12 * nx * a0, -0.14 * ny * a0, nz * a0],
    ])
    frac = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                frac.append([ix / nx, iy / ny, iz / nz])
                frac.append([(ix + 0.5) / nx, (iy + 0.5) / ny, (iz + 0.5) / nz])
    frac = np.array(frac, dtype=float)
    pos = frac @ cell + rng.normal(0.0, 0.14, size=(len(frac), 3))

    species_order = ["Mo", "Ta", "V", "W"]
    # Unequal composition (80 Mo, 70 Ta, 60 V, 40 W = 250 atoms) with thermal distortion -> alpha_ab != alpha_ba
    symbols = ["Mo"] * 80 + ["Ta"] * 70 + ["V"] * 60 + ["W"] * 40
    rng.shuffle(symbols)

    atoms = Atoms(symbols=symbols, positions=pos, cell=cell, pbc=pbc_flags)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", species_order)

    cutoffs = [2.65, 3.30, 4.20]
    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 2.65 3.30 4.20",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_sro_out(tmp_path / "sro.out")
    ref = _ase_reference_sro(atoms, species_order, cutoffs)
    assert len(rows) == 3
    for s in range(3):
        np.testing.assert_allclose(rows[s][2], ref[s], atol=1e-5)


def test_dynamic_trajectory_and_vcsgc_variable_composition_against_ase(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Compare on-the-fly `compute_sro` row-by-row against offline `dump_xyz` + ASE post-processing
    in a live variable-composition `mc vcsgc` run (including species depletion -> `nan`).
    """
    if not UNEP_POTENTIAL.exists():
        pytest.skip("Song-2024-UNEP-v1 potential file not available")

    rng = np.random.default_rng(20261128)
    nx, ny, nz = 4, 4, 4
    a0 = 3.16
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                coords.append(np.array([ix, iy, iz], dtype=float) * a0)
                coords.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
    species_order = ["Mo", "Ta", "V", "W"]
    # Start with 1 V atom out of 128 and high chemical potential on V so V depletes deterministically
    symbols = ["Mo"] * 42 + ["Ta"] * 43 + ["V"] * 1 + ["W"] * 42
    rng.shuffle(symbols)

    atoms = Atoms(symbols=symbols, positions=coords, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)

    (tmp_path / "run.in").write_text(
        "\n".join([
            f"potential {UNEP_POTENTIAL}",
            "velocity 800",
            "time_step 1.0",
            "ensemble nvt_ber 800 800 100",
            "mc vcsgc 2 350 800 800 4 Mo 0.0 Ta -0.45 V 5.00 W -0.30 100",
            "compute_sro 2 2.95 3.80",
            "dump_xyz 2 traj.xyz",
            "run 10",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    headers, rows = _parse_sro_out(tmp_path / "sro.out")
    expected_pairs = [f"{a}-{b}" for a in species_order for b in species_order]
    assert headers == [["step", "shell", *expected_pairs]]

    traj_frames = read(str(tmp_path / "traj.xyz"), index=":", format="extxyz")
    assert len(traj_frames) == 5
    assert len(rows) == 10  # 5 sampled steps x 2 shells

    saw_nan = False
    for frame_idx, frame in enumerate(traj_frames):
        expected_step = (frame_idx + 1) * 2
        ref = _ase_reference_sro(frame, species_order, [2.95, 3.80])
        for s in range(2):
            step_out, shell_out, vals_out = rows[frame_idx * 2 + s]
            assert step_out == expected_step
            assert shell_out == s + 1
            nan_mask = np.isnan(ref[s])
            assert np.array_equal(np.isnan(vals_out), nan_mask)
            if nan_mask.any():
                saw_nan = True
            np.testing.assert_allclose(vals_out[~nan_mask], ref[s][~nan_mask], atol=1e-5)

    assert saw_nan, "Expected V to deplete to 0 atoms and produce nan entries during VCSGC"


def test_multiple_runs_append_and_empty_inner_shell_nan(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify multi-run appending to `sro.out` (including recovering distinct per-run shell cutoffs
    and shell counts directly from the `# cutoffs` headers) and `nan` output for an empty shell.
    """
    nx, ny, nz = 4, 4, 4
    a0 = 3.16
    positions = []
    symbols = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                positions.append(np.array([ix, iy, iz], dtype=float) * a0)
                symbols.append("Mo")
                positions.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
                symbols.append("Ta")

    atoms = Atoms(symbols=symbols, positions=positions, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", ["Mo", "Ta"])

    # Run 1 (2 shells): (0, 1.50] A -> empty (nan); (1.50, 2.95] A -> B2 1NN
    # Run 2 (3 shells): (0, 2.95] A -> B2 1NN; (2.95, 3.80] A -> B2 2NN; (3.80, 4.65] A -> B2 3NN
    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 1.50 2.95",
            "run 1",
            "ensemble nve",
            "compute_sro 1 2.95 3.80 4.65",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    blocks = _parse_sro_blocks(tmp_path / "sro.out")
    assert len(blocks) == 2

    cutoffs_run1, hdr_run1, rows_run1 = blocks[0]
    assert np.allclose(cutoffs_run1, [1.50, 2.95])
    assert hdr_run1 == ["step", "shell", "Mo-Mo", "Mo-Ta", "Ta-Mo", "Ta-Ta"]
    assert len(rows_run1) == 2
    assert np.isnan(rows_run1[0][2]).all()
    np.testing.assert_allclose(rows_run1[1][2], [1.0, -1.0, -1.0, 1.0], atol=1e-5)

    cutoffs_run2, hdr_run2, rows_run2 = blocks[1]
    assert np.allclose(cutoffs_run2, [2.95, 3.80, 4.65])
    assert hdr_run2 == ["step", "shell", "Mo-Mo", "Mo-Ta", "Ta-Mo", "Ta-Ta"]
    assert len(rows_run2) == 3
    np.testing.assert_allclose(rows_run2[0][2], [1.0, -1.0, -1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(rows_run2[1][2], [-1.0, 1.0, 1.0, -1.0], atol=1e-5)
    np.testing.assert_allclose(rows_run2[2][2], [-1.0, 1.0, 1.0, -1.0], atol=1e-5)

    # Also verify reconstructing reference SRO solely from the cutoffs recorded in `sro.out`
    for blk_cutoffs, _, blk_rows in blocks:
        ref = _ase_reference_sro(atoms, ["Mo", "Ta"], blk_cutoffs)
        for s, (_, shell_idx, vals) in enumerate(blk_rows):
            assert shell_idx == s + 1
            nan_mask = np.isnan(ref[s])
            assert np.array_equal(np.isnan(vals), nan_mask)
            np.testing.assert_allclose(vals[~nan_mask], ref[s][~nan_mask], atol=1e-5)


def test_many_species_global_atomic_fallback_against_ase(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify the global-memory atomic fallback path when M * K * K > 512 (9 species, 7 shells = 567 bins)."""
    rng = np.random.default_rng(20261130)
    nx, ny, nz = 5, 5, 5
    a0 = 3.16
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                coords.append(np.array([ix, iy, iz], dtype=float) * a0)
                coords.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
    pos = np.array(coords, dtype=float) + rng.normal(0.0, 0.06, size=(len(coords), 3))

    species9 = ["Ti", "V", "Cr", "Zr", "Nb", "Mo", "Hf", "Ta", "W"]
    symbols = [species9[i % len(species9)] for i in range(len(pos))]
    rng.shuffle(symbols)

    atoms = Atoms(symbols=symbols, positions=pos, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", species9)

    cutoffs = [2.60, 2.85, 3.10, 3.40, 4.10, 4.60, 5.00]  # 7 shells x 81 pairs = 567 > 512
    cutoff_str = " ".join(f"{c:.2f}" for c in cutoffs)
    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            f"compute_sro 1 {cutoff_str}",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode == 0, f"GPUMD failed:\n{res.stdout}\n{res.stderr}"

    _, rows = _parse_sro_out(tmp_path / "sro.out")
    ref = _ase_reference_sro(atoms, species9, cutoffs)
    assert len(rows) == len(cutoffs)
    for s in range(len(cutoffs)):
        nan_mask = np.isnan(ref[s])
        assert np.array_equal(np.isnan(rows[s][2]), nan_mask)
        np.testing.assert_allclose(rows[s][2][~nan_mask], ref[s][~nan_mask], atol=1e-5)


def test_intermediate_box_four_cells_and_thin_nonperiodic_slab_against_ase(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    """Verify (1) periodic boxes with 2 * rc_max < thickness < 2.5 * rc_max (4 cells per axis via
    `get_neighbor_cell_offset_range`) and (2) non-periodic thin slabs where the non-periodic
    thickness is <= 2 * rc_max (`Box::is_small_box` checks periodic directions only).
    """
    rng = np.random.default_rng(20261202)
    nx, ny, nz = 4, 4, 4
    a0 = 3.16  # box length = 12.64 A
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                coords.append(np.array([ix, iy, iz], dtype=float) * a0)
                coords.append((np.array([ix, iy, iz], dtype=float) + 0.5) * a0)
    pos = np.array(coords, dtype=float) + rng.normal(0.0, 0.10, size=(len(coords), 3))
    species = ["Mo", "Ta", "V"]
    symbols = [species[i % 3] for i in range(len(pos))]
    rng.shuffle(symbols)

    # Case 1: 2 * 5.80 = 11.60 < 12.64 < 14.50 = 2.5 * 5.80 -> num_bins = 4 along x, y, z
    sub1 = tmp_path / "four_cells"
    sub1.mkdir()
    atoms1 = Atoms(symbols=symbols, positions=pos, cell=[nx * a0, ny * a0, nz * a0], pbc=True)
    _write_extxyz(sub1 / "model.xyz", atoms1)
    _write_multi_lj_potential(sub1 / "lj.txt", species)
    cutoffs1 = [2.95, 3.80, 5.80]
    (sub1 / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 2.95 3.80 5.80",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )
    res1 = _run_gpumd(gpumd_command, sub1)
    assert res1.returncode == 0, f"GPUMD failed on 4-cell box:\n{res1.stdout}\n{res1.stderr}"
    _, rows1 = _parse_sro_out(sub1 / "sro.out")
    ref1 = _ase_reference_sro(atoms1, species, cutoffs1)
    for s in range(len(cutoffs1)):
        np.testing.assert_allclose(rows1[s][2], ref1[s], atol=1e-5)

    # Case 2: Non-periodic z slab with z thickness 6.0 A <= 2 * 4.20 = 8.40 A (x, y periodic 15.8 A)
    sub2 = tmp_path / "thin_slab"
    sub2.mkdir()
    slab_coords = []
    for ix in range(5):
        for iy in range(5):
            for iz in range(2):
                slab_coords.append(np.array([ix * a0, iy * a0, 1.0 + iz * 2.5], dtype=float))
    slab_pos = np.array(slab_coords, dtype=float) + rng.normal(0.0, 0.08, size=(len(slab_coords), 3))
    slab_syms = [species[i % 3] for i in range(len(slab_pos))]
    rng.shuffle(slab_syms)
    atoms2 = Atoms(
        symbols=slab_syms,
        positions=slab_pos,
        cell=[5 * a0, 5 * a0, 6.0],
        pbc=(True, True, False),
    )
    _write_extxyz(sub2 / "model.xyz", atoms2)
    _write_multi_lj_potential(sub2 / "lj.txt", species)
    cutoffs2 = [2.95, 4.20]
    (sub2 / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 0.0",
            "velocity 1",
            "ensemble nve",
            "compute_sro 1 2.95 4.20",
            "run 1",
        ]) + "\n",
        encoding="utf-8",
    )
    res2 = _run_gpumd(gpumd_command, sub2)
    assert res2.returncode == 0, f"GPUMD failed on non-periodic slab:\n{res2.stdout}\n{res2.stderr}"
    _, rows2 = _parse_sro_out(sub2 / "sro.out")
    ref2 = _ase_reference_sro(atoms2, species, cutoffs2)
    for s in range(len(cutoffs2)):
        np.testing.assert_allclose(rows2[s][2], ref2[s], atol=1e-5)


@pytest.mark.parametrize(
    "cmd_line, expected_err",
    [
        ("compute_sro 5", "compute_sro should have at least 2 parameters"),
        ("compute_sro 0 2.95", "sampling interval for compute_sro should be positive"),
        ("compute_sro -2 2.95", "sampling interval for compute_sro should be positive"),
        ("compute_sro abc 2.95", "sampling interval for compute_sro should be an integer"),
        ("compute_sro 20 2.95", "SRO sampling interval should not exceed the number of MD steps"),
        ("compute_sro 2 0.0", "radial cutoff for compute_sro should be positive"),
        ("compute_sro 2 -3.0", "radial cutoff for compute_sro should be positive"),
        ("compute_sro 2 3.0 3.0", "radial cutoffs for compute_sro should be strictly increasing"),
        ("compute_sro 2 3.5 2.9", "radial cutoffs for compute_sro should be strictly increasing"),
        (
            "compute_sro 2 6.32",
            "The box has a thickness <= 2 SRO radial cutoffs in a periodic direction",
        ),
        (
            "compute_sro 2 6.50",
            "The box has a thickness <= 2 SRO radial cutoffs in a periodic direction",
        ),
    ],
)
def test_compute_sro_invalid_inputs_rejected(
    tmp_path: Path, gpumd_command: list[str], cmd_line: str, expected_err: str
) -> None:
    nx, ny, nz = 4, 4, 4
    a0 = 3.16  # box length = 12.64 A (== 2 * 6.32 A and < 2 * 6.50 A)
    atoms = Atoms(
        symbols=["Mo", "Ta"] * (nx * ny * nz),
        positions=[
            (np.array([ix, iy, iz], dtype=float) + offset) * a0
            for ix in range(nx)
            for iy in range(ny)
            for iz in range(nz)
            for offset in (0.0, 0.5)
        ],
        cell=[nx * a0, ny * a0, nz * a0],
        pbc=True,
    )
    _write_extxyz(tmp_path / "model.xyz", atoms)
    _write_multi_lj_potential(tmp_path / "lj.txt", ["Mo", "Ta"])

    (tmp_path / "run.in").write_text(
        "\n".join([
            "potential lj.txt",
            "time_step 1.0",
            "velocity 10",
            "ensemble nve",
            cmd_line,
            "run 5",
        ]) + "\n",
        encoding="utf-8",
    )

    res = _run_gpumd(gpumd_command, tmp_path)
    assert res.returncode != 0
    combined = res.stdout + "\n" + res.stderr
    assert expected_err in combined, f"Expected '{expected_err}' in output:\n{combined}"
