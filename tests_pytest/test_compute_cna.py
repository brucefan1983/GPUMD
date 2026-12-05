"""Focused tests for the `compute_cna` Action (Common Neighbor Analysis): ideal crystals,
stacking faults, diamond polytypes, distorted cells, group filtering, and input validation.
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
from ase.io import write


pytestmark = pytest.mark.fast

BASE_COLUMNS = ["step", "OTHER", "FCC", "HCP", "BCC", "ICO"]
DIAMOND_COLUMNS = [*BASE_COLUMNS, "CUBIC_DIAMOND", "HEX_DIAMOND"]


def _run_cna(
    workdir: Path,
    gpumd_command: list[str],
    atoms: Atoms,
    cna_lines: list[str],
    groups: list[int] | None = None,
) -> subprocess.CompletedProcess:
    """Run a zero-time-step LJ calculation with `cna_lines` placed before each `run` command."""
    workdir.mkdir(parents=True, exist_ok=True)
    model = atoms.copy()
    if groups is not None:
        model.arrays["group"] = np.asarray(groups, dtype=int)
    write(workdir / "model.xyz", model, format="extxyz")
    symbols = sorted(set(atoms.get_chemical_symbols()))
    pair = "0.001 2.0 3.0"
    (workdir / "lj.txt").write_text(
        "\n".join([f"lj {len(symbols)} " + " ".join(symbols), *[pair] * len(symbols) ** 2]) + "\n",
        encoding="utf-8",
    )
    lines = ["potential lj.txt", "time_step 0.0", "velocity 1"]
    for cna_line in cna_lines:
        lines += ["ensemble nve", cna_line]
    (workdir / "run.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return subprocess.run(
        gpumd_command, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120
    )


def _parse_cna_blocks(path: Path) -> list[tuple[list[str], list[str], list[tuple[int, np.ndarray]]]]:
    """Parse `cna.out` into per-run blocks of `(command_header, column_header, rows)`."""
    blocks: list[tuple[list[str], list[str], list[tuple[int, np.ndarray]]]] = []
    command: list[str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if tokens[0] == "compute_cna":
                assert command is None
                command = tokens
            else:
                assert command is not None
                blocks.append((command, tokens, []))
                command = None
        elif line.strip():
            values = [int(x) for x in line.split()]
            blocks[-1][2].append((values[0], np.array(values[1:], dtype=int)))
    assert command is None
    return blocks


def _single_counts(workdir: Path, columns: list[str]) -> np.ndarray:
    blocks = _parse_cna_blocks(workdir / "cna.out")
    assert len(blocks) == 1 and blocks[0][1] == columns and len(blocks[0][2]) == 1
    return blocks[0][2][0][1]


# --- Independent Python adaptive CNA reference ---

def _ref_max_bonds_in_connected_component(sub_adj: list[list[int]]) -> int:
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
        sub_adj = [[j for j, b in enumerate(cn) if b != a and bonded[a, b]] for a in cn]
        n_bonds = sum(len(adj) for adj in sub_adj) // 2
        sig = (len(cn), n_bonds, _ref_max_bonds_in_connected_component(sub_adj))
        counts[sig] = counts.get(sig, 0) + 1
    return counts


def _ref_close_packed_class(sigs: dict[tuple[int, int, int], int]) -> int:
    if sigs.get((4, 2, 1), 0) == 12:
        return 1
    if sigs.get((4, 2, 1), 0) == 6 and sigs.get((4, 2, 2), 0) == 6:
        return 2
    return 0


def _python_reference_cna_counts(atoms: Atoms, rc: float = 6.0, diamond: bool = False) -> np.ndarray:
    """Adaptive CNA counts (Stukowski 2012), optionally with diamond identification (Maras 2016)."""
    pos = atoms.get_positions()
    cell = np.array(atoms.get_cell(), dtype=float)
    pbc = atoms.get_pbc()
    n = len(pos)
    diff = pos[None, :, :] - pos[:, None, :]
    if np.any(pbc):
        s = diff @ np.linalg.inv(cell)
        for d in range(3):
            if pbc[d]:
                s[..., d] -= np.rint(s[..., d])
        diff = s @ cell
    dist_sq = np.sum(diff * diff, axis=-1)
    c12 = 0.5 * (1.0 + math.sqrt(2.0))

    nbrs, vecs, radii = [], [], []
    for i in range(n):
        ranked = sorted((dist_sq[i, j], j) for j in range(n) if j != i and dist_sq[i, j] <= rc * rc)[:14]
        nbrs.append([j for _, j in ranked])
        vecs.append(diff[i, nbrs[i]])
        radii.append(np.sqrt([d2 for d2, _ in ranked]))

    types = np.zeros(n, dtype=int)
    for i in range(n):
        if diamond and len(nbrs[i]) >= 4 and all(len(nbrs[j]) >= 4 for j in nbrs[i][:4]):
            second = []
            for a in range(4):
                j = nbrs[i][a]
                for b in range(4):
                    if nbrs[j][b] != i:
                        second.append(vecs[i][a] + vecs[j][b])
            second = np.array(second)
            points = np.vstack([np.zeros(3), second])
            gaps = np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=-1)
            np.fill_diagonal(gaps, np.inf)
            if len(second) == 12 and np.min(gaps) > 1e-8:
                rc_d = c12 * float(np.mean(np.linalg.norm(second, axis=1)))
                cls = _ref_close_packed_class(_ref_sig_counts(second, rc_d * rc_d))
                if cls:
                    types[i] = cls + 4
                    continue
        m = len(nbrs[i])
        if m >= 12:
            rc_12 = c12 * float(np.mean(radii[i][:12]))
            sigs = _ref_sig_counts(vecs[i][:12], rc_12 * rc_12)
            cls = _ref_close_packed_class(sigs) or (4 if sigs.get((5, 5, 5), 0) == 12 else 0)
            if cls:
                types[i] = cls
                continue
        if m >= 14:
            r = radii[i]
            rc_bcc = c12 * (float(np.sum(r[:8])) * 2.0 / math.sqrt(3.0) + float(np.sum(r[8:14]))) / 14.0
            sigs = _ref_sig_counts(vecs[i][:14], rc_bcc * rc_bcc)
            if sigs.get((6, 6, 6), 0) == 8 and sigs.get((4, 4, 4), 0) == 6:
                types[i] = 3
    n_classes = 7 if diamond else 5
    return np.bincount(types, minlength=n_classes)[:n_classes]


# --- Test cases ---

@pytest.mark.parametrize(
    "atoms, expected_idx, cutoff_rc",
    [
        (bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4), 1, 3.09),
        (bulk("Mg", "hcp", a=3.21, c=3.21 * math.sqrt(8.0 / 3.0)) * (5, 5, 3), 2, 3.87),
        (bulk("Fe", "bcc", a=2.866, cubic=True) * (5, 5, 5), 3, 3.46),
    ],
    ids=["FCC", "HCP", "BCC"],
)
def test_ideal_crystals_adaptive_and_cutoff(
    tmp_path: Path, gpumd_command: list[str], atoms: Atoms, expected_idx: int, cutoff_rc: float
) -> None:
    expected = np.zeros(5, dtype=int)
    expected[expected_idx] = len(atoms)
    for name, line in [("adaptive", "compute_cna 1 adaptive"), ("cutoff", f"compute_cna 1 cutoff {cutoff_rc}")]:
        res = _run_cna(tmp_path / name, gpumd_command, atoms, [line + "\nrun 1"])
        assert res.returncode == 0, res.stdout + res.stderr
        np.testing.assert_array_equal(_single_counts(tmp_path / name, BASE_COLUMNS), expected)


def test_icosahedral_center_in_dilute_cell_grid(tmp_path: Path, gpumd_command: list[str]) -> None:
    # 13-atom Mackay icosahedron: one ICO center and 12 surface atoms. The 30 A box gives
    # 10 x 10 x 10 cells, many more cells than atoms.
    ico = Icosahedron("Cu", noshells=2, latticeconstant=3.615)
    ico.set_cell([30.0, 30.0, 30.0])
    ico.center()
    ico.set_pbc(True)
    res = _run_cna(tmp_path, gpumd_command, ico, ["compute_cna 1 adaptive\nrun 1"])
    assert res.returncode == 0, res.stdout + res.stderr
    np.testing.assert_array_equal(_single_counts(tmp_path, BASE_COLUMNS), [12, 0, 0, 0, 1])


@pytest.mark.parametrize(
    "atoms, column",
    [
        (bulk("Si", "diamond", a=5.431, cubic=True) * (3, 3, 3), 5),
        (bulk("SiC", "wurtzite", a=3.08, c=3.08 * math.sqrt(8.0 / 3.0), u=0.375) * (5, 5, 3), 6),
    ],
    ids=["cubic", "hexagonal"],
)
def test_diamond_polytypes(tmp_path: Path, gpumd_command: list[str], atoms: Atoms, column: int) -> None:
    # Second neighbors in Si (3.84 A) and wurtzite SiC (3.08 A) lie beyond rc_max = 3.0 A.
    res = _run_cna(tmp_path, gpumd_command, atoms, ["compute_cna 1 adaptive rc_max 3.0 diamond\nrun 1"])
    assert res.returncode == 0, res.stdout + res.stderr
    expected = np.zeros(7, dtype=int)
    expected[column] = len(atoms)
    np.testing.assert_array_equal(_single_counts(tmp_path, DIAMOND_COLUMNS), expected)


def test_fcc_intrinsic_stacking_fault_produces_two_hcp_planes(
    tmp_path: Path, gpumd_command: list[str]
) -> None:
    # Remove one layer from a periodic 9-layer ABC stack to obtain ABCABCAB.
    a0 = 3.615
    slab = fcc111("Cu", size=(6, 6, 9), a=a0, periodic=True)
    slab.info.pop("adsorbate_info", None)
    top = np.max(slab.positions[:, 2])
    faulted = slab[slab.positions[:, 2] < top - 0.1]
    cell = faulted.get_cell()
    cell[2, 2] = 8.0 * a0 / math.sqrt(3.0)
    faulted.set_cell(cell, scale_atoms=False)
    faulted.set_pbc(True)

    res = _run_cna(tmp_path, gpumd_command, faulted, ["compute_cna 1 adaptive\nrun 1"])
    assert res.returncode == 0, res.stdout + res.stderr
    # 8 layers x 36 atoms: 6 FCC layers and 2 HCP layers at the fault.
    np.testing.assert_array_equal(_single_counts(tmp_path, BASE_COLUMNS), [0, 216, 72, 0, 0])
    np.testing.assert_array_equal(_python_reference_cna_counts(faulted), [0, 216, 72, 0, 0])


@pytest.mark.parametrize("pbc_flags", [(True, True, True), (True, True, False)], ids=["ppp", "ppf"])
def test_distorted_triclinic_cell_against_python_reference(
    tmp_path: Path, gpumd_command: list[str], pbc_flags: tuple[bool, bool, bool]
) -> None:
    rng = np.random.default_rng(20261130)
    atoms = bulk("Cu", "fcc", a=3.62, cubic=True) * (4, 4, 4)
    shear = np.array([[1.0, 0.03, -0.02], [0.0, 1.01, 0.02], [0.0, 0.0, 0.99]])
    atoms.set_cell(np.array(atoms.get_cell()) @ shear, scale_atoms=True)
    atoms.positions += rng.normal(0.0, 0.08, size=atoms.positions.shape)
    del atoms[[5, 42, 110]]
    atoms.set_pbc(pbc_flags)

    res = _run_cna(tmp_path, gpumd_command, atoms, ["compute_cna 1 adaptive diamond\nrun 1"])
    assert res.returncode == 0, res.stdout + res.stderr
    np.testing.assert_array_equal(
        _single_counts(tmp_path, DIAMOND_COLUMNS), _python_reference_cna_counts(atoms, diamond=True)
    )


def test_group_filtering_and_multi_run_append(tmp_path: Path, gpumd_command: list[str]) -> None:
    """Group atoms are the only centers, but every atom remains a neighbor candidate."""
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)
    groups = [int(z >= 0.5 * atoms.get_cell()[2, 2]) for z in atoms.positions[:, 2]]
    n_g0 = groups.count(0)
    n_g1 = groups.count(1)
    res = _run_cna(
        tmp_path,
        gpumd_command,
        atoms,
        [
            "compute_cna 1 adaptive group 0 0\nrun 2",
            "compute_cna 1 adaptive group 0 1 diamond rc_max 5.8\nrun 1",
            "compute_cna 1 cutoff 3.09\nrun 1",
        ],
        groups=groups,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    blocks = _parse_cna_blocks(tmp_path / "cna.out")
    assert [block[0] for block in blocks] == [
        ["compute_cna", "1", "adaptive", "rc_max", "6", "group", "0", "0"],
        ["compute_cna", "1", "adaptive", "rc_max", "5.8", "diamond", "group", "0", "1"],
        ["compute_cna", "1", "cutoff", "3.09"],
    ]
    assert [block[1] for block in blocks] == [BASE_COLUMNS, DIAMOND_COLUMNS, BASE_COLUMNS]
    assert [[step for step, _ in block[2]] for block in blocks] == [[1, 2], [1], [1]]
    np.testing.assert_array_equal(blocks[0][2][0][1], [0, n_g0, 0, 0, 0])
    np.testing.assert_array_equal(blocks[0][2][1][1], [0, n_g0, 0, 0, 0])
    np.testing.assert_array_equal(blocks[1][2][0][1], [0, n_g1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(blocks[2][2][0][1], [0, len(atoms), 0, 0, 0])


@pytest.mark.parametrize(
    "cna_line, expected_err",
    [
        ("compute_cna 1", "compute_cna should have at least 2 parameters"),
        ("compute_cna 0 adaptive", "sampling interval for compute_cna should be positive"),
        ("compute_cna 10 adaptive", "CNA sampling interval should not exceed the number of MD steps"),
        ("compute_cna 1 unknown_mode", "mode for compute_cna should be 'adaptive' or 'cutoff'"),
        ("compute_cna 1 cutoff -2.5", "radial cutoff for compute_cna should be positive"),
        (
            "compute_cna 1 adaptive rc_max 7.23",
            "The box has a thickness <= 2 CNA radial cutoffs in a periodic direction",
        ),
        ("compute_cna 1 cutoff 3.0 diamond", "Option 'diamond' is only valid in adaptive mode"),
        ("compute_cna 1 adaptive diamond diamond", "Option 'diamond' is specified more than once"),
        ("compute_cna 1 adaptive bad_opt", "Unrecognized argument in compute_cna"),
    ],
)
def test_invalid_inputs_rejected(
    tmp_path: Path, gpumd_command: list[str], cna_line: str, expected_err: str
) -> None:
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True) * (4, 4, 4)  # box length 14.46 A = 2 * 7.23 A
    res = _run_cna(tmp_path, gpumd_command, atoms, [cna_line + "\nrun 2"])
    assert res.returncode != 0
    assert expected_err in res.stdout + res.stderr


@pytest.mark.parametrize("cutoff", ["0.025", "1e-9"])
def test_oversized_cell_grid_rejected(tmp_path: Path, gpumd_command: list[str], cutoff: str) -> None:
    # 0.025 A needs 1280**3 cells, within int range but far above 64 cells per atom.
    # 1e-9 A overflows the bin count along a single axis.
    atoms = Atoms("Ar4", positions=[(1, 1, 1), (1, 5, 5), (5, 1, 5), (5, 5, 1)], cell=[16] * 3, pbc=True)
    res = _run_cna(tmp_path, gpumd_command, atoms, [f"compute_cna 1 cutoff {cutoff}\nrun 1"])
    assert res.returncode != 0
    assert "The CNA cell grid exceeds the supported number of bins" in res.stdout + res.stderr
    assert not (tmp_path / "cna.out").exists()
