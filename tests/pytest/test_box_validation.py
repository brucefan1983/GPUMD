"""Cell geometry validation and independent Lennard-Jones MIC checks."""

import itertools
import os
import shutil
import subprocess

import numpy as np
import pytest

from input_validation_helpers import POTENTIAL, assert_rejected_input
from tests.common.runtime import resolve_device_environment


BOX_ERROR = 'Orthogonal box lengths must be positive.'
PAIR_DISTANCE = 1.25
PHONON_INPUT = 'replicate 1 1 1\n' + POTENTIAL + 'compute_phonon 0.005 2\n'
RUN_INPUT = (POTENTIAL + 'ensemble nve\ntime_step 0\n'
             'dump_xyz 1 state.xyz force potential precision double\nrun 1\n')


def _write_inputs(tmp_path, cell):
    directory = tmp_path / 'inputs'
    directory.mkdir()
    cell = np.asarray(cell, dtype=float)
    # The nearest image of atom 1 relative to atom 0 lies across the a boundary.
    fractional = np.array([[0.01, 0.2, 0.3], [1.01 - PAIR_DISTANCE / 30, 0.2, 0.3]])
    positions = fractional @ cell
    lattice = ' '.join(f'{v:.17g}' for v in cell.ravel())
    rows = ['Ar ' + ' '.join(f'{v:.17g}' for v in position) + ' 0 0 0'
            for position in positions]
    model = directory / 'model.xyz'
    model.write_text(
        f'2\nLattice="{lattice}" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n' + '\n'.join(rows) + '\n',
        encoding='utf-8',
    )
    potential = directory / 'potential.txt'
    potential.write_text('lj 1 Ar\n1.0 1.0 2.0\n', encoding='utf-8')
    return {'model.xyz': model, 'potential.txt': potential}


@pytest.mark.parametrize('signs', [signs for signs in itertools.product((1, -1), repeat=3)
                                   if signs != (1, 1, 1)])
def test_negative_diagonal_cell_rejected(tmp_path, gpumd_command, signs):
    inputs = _write_inputs(tmp_path, np.diag(30 * np.asarray(signs)))
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    assert_rejected_input(run_dir, gpumd_command, RUN_INPUT, BOX_ERROR, inputs)


@pytest.mark.parametrize('increment', ['-60 0 0', '-60 -60 0'])
def test_change_box_rejects_negative_lengths(tmp_path, gpumd_command, increment):
    inputs = _write_inputs(tmp_path, np.diag([30, 30, 30]))
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    run_input = POTENTIAL + f'change_box {increment}\n' + RUN_INPUT[len(POTENTIAL):]
    assert_rejected_input(run_dir, gpumd_command, run_input, BOX_ERROR, inputs)


@pytest.mark.parametrize('cell', [
    pytest.param([[30, 0, 0], [0, 30, 0], [0, 0, 30]], id='positive-diagonal'),
    pytest.param([[0, 30, 0], [0, 0, 30], [30, 4, 0]], id='zero-diagonal-skew'),
    pytest.param([[-30, 0, 0], [4, -30, 0], [0, 0, 30]], id='negative-diagonal-skew'),
    pytest.param([[0, 30, 0], [30, 0, 0], [0, 0, 30]], id='left-handed-nondiagonal'),
])
def test_valid_cell_lj_energy_and_forces(tmp_path, gpumd_command, cell):
    inputs = _write_inputs(tmp_path, cell)
    _check_lj_pair(tmp_path, gpumd_command, inputs, RUN_INPUT, cell)


def test_change_box_rebuilds_neighbors(tmp_path, gpumd_command):
    inputs = _write_inputs(tmp_path, np.diag([90, 30, 30]))
    run_input = (POTENTIAL + 'ensemble nve\ntime_step 0\nrun 1\nchange_box -60 0 0\n'
                 + RUN_INPUT[len(POTENTIAL):])
    _check_lj_pair(tmp_path, gpumd_command, inputs, run_input, np.diag([30, 30, 30]))


def _check_lj_pair(tmp_path, gpumd_command, inputs, run_input, cell):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    for name, source in inputs.items():
        shutil.copyfile(source, run_dir / name)
    (run_dir / 'run.in').write_text(run_input, encoding='utf-8')
    result = subprocess.run(
        [gpumd_command], cwd=run_dir, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = run_dir / 'state.xyz'
    lines = output.read_text().splitlines()
    assert len(lines) == 4 and lines[0].strip() == '2'
    assert 'Properties=species:S:1:pos:R:3:forces:R:3:energy_atom:R:1' in lines[1]
    values = np.loadtxt(output, skiprows=2, usecols=(4, 5, 6, 7), ndmin=2)
    assert np.isfinite(values).all()
    r = PAIR_DISTANCE
    energy = 4 * (r**-12 - r**-6)
    # Force on atom 0: (dU/dr) times the unit vector to the nearest image of atom 1.
    force0 = -24 * (r**-7 - 2 * r**-13) * np.asarray(cell[0]) / 30
    np.testing.assert_allclose(values[:, :3], [force0, -force0], rtol=2e-4, atol=1e-5)
    np.testing.assert_allclose(values[:, 3], energy / 2, rtol=2e-4, atol=1e-5)


def _run_boundary_pair(tmp_path, gpumd_command, potential, ensemble):
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="2048 0 0 0 16 0 0 0 16" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n'
        'Ar 0.5 8 8 0 0 0\nAr 2047.35277 8 8 0 0 0\n')
    (tmp_path / 'potential.txt').write_text(potential)
    (tmp_path / 'run.in').write_text(
        POTENTIAL + f'ensemble {ensemble}\ntime_step 0\n'
        'dump_xyz 1 state.xyz force potential virial precision double\nrun 1\n')
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=range(1, 17))
    assert state.shape == (2, 16) and np.isfinite(state).all()
    return state


@pytest.mark.parametrize('ensemble', ['nve', 'pimd 2 300 300 100', 'pimd 4 300 300 100'])
def test_boundary_pair_precision(tmp_path, gpumd_command, ensemble):
    state = _run_boundary_pair(tmp_path, gpumd_command, 'lj 1 Ar\n1 1 2\n', ensemble)
    np.testing.assert_allclose(state[:, 0], [0.5, 2047.35277], rtol=0, atol=1e-10)
    r = 1.14723
    force = -24 * (r**-7 - 2 * r**-13)
    np.testing.assert_allclose(state[:, 3], [force, -force], rtol=0, atol=1e-5)


def test_fcp_reference_precision(tmp_path, gpumd_command):
    (tmp_path / 'r0.in').write_text('0.499999 8 8\n2047.352771 8 8\n')
    (tmp_path / 'clusters_order2.in').write_text('4\n0 0 0\n1 1 0\n0 1 1\n1 0 1\n')
    (tmp_path / 'fcs_order2.in').write_text('2\n' + ''.join(
        f'{a} {b} {sign if a == b else 0}\n'
        for sign in (1, -1) for a in range(3) for b in range(3)))
    state = _run_boundary_pair(tmp_path, gpumd_command, 'fcp 1 Ar\n2 2\n.\n', 'nve')
    np.testing.assert_allclose(state[:, 3], [-2e-6, 2e-6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(state[:, 6], 1e-12, rtol=1e-6, atol=0)
    np.testing.assert_allclose(state[:, 7], -0.5 * 1.147228e-6, rtol=1e-6, atol=0)


@pytest.mark.parametrize('travel, skew', [(0.499999, False), (0.500001, False), (0.49958938, True)])
def test_lj_buffered_neighbor_across_boundary(tmp_path, gpumd_command, travel, skew):
    if skew:
        lattice = '500 500 0 450 470 0 0 0 20'
        first = np.array([226.89539735172076, 236.62941873862508, 10.0])
        second = np.array([723.1046026482793, 733.3705812613749, 10.0])
    else:
        lattice = '130.000008 0 0 0 20 0 0 0 20'
        first = np.array([1.25, 7.0, 10.0])
        second = first + [130.000008, 0, 0] + 4.999997 * np.array([-np.cos(1.0474), np.sin(1.0474), 0])
    image = np.fromstring(lattice, sep=' ')[:3]
    vector = second - first - image
    distance = np.linalg.norm(vector)
    direction = vector / distance
    rows = []
    for position, step in [(first, travel), (second, -travel)]:
        rows.append('Ar ' + ' '.join(f'{v:.17g}' for v in [*position, *(step * direction)]))
    (tmp_path / 'model.xyz').write_text(
        f'2\nLattice="{lattice}" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n' + '\n'.join(rows) + '\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 4\n')
    (tmp_path / 'run.in').write_text(
        POTENTIAL + 'ensemble nve\ntime_step 1\n'
        'dump_xyz 1 state.xyz force potential precision double\nrun 1\n')
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=range(1, 8))
    r = distance - 2 * travel
    np.testing.assert_allclose(state[1, :3] - state[0, :3] - image,
                               r * direction, rtol=0, atol=1e-10)
    force = 24 * (r**-7 - 2 * r**-13) * direction
    np.testing.assert_allclose(state[:, 3:6], [force, -force], rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(state[:, 6], 2 * (r**-12 - r**-6), rtol=1e-5)


@pytest.mark.parametrize('points, message', [
    ('', 'at least one point'),
    (' \t\n\n', 'at least one point'),
    ('# path\n  # points\n', 'at least one point'),
    ('0 0 0 G\n\n0.5 0 0 X\n', 'at least two points'),
    ('0 0 0 G\n0.5 0 0 X\n\n0.25 0 0 P\n', 'at least two points'),
    ('0 0 0 G\n\n0.5 0 0 X\n0.25 0 0 P\n', 'at least two points'),
    ('0 0 0.5 G\n', 'Gamma (0 0 0)'),
], ids=['empty', 'blank', 'comments', 'isolated', 'trailing', 'leading', 'non-gamma'])
def test_phonon_rejects_invalid_kpoints(tmp_path, gpumd_command, points, message):
    inputs = _write_inputs(tmp_path, np.diag([30, 30, 30]))
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    (run_dir / 'kpoints.in').write_text(points)
    assert_rejected_input(run_dir, gpumd_command, PHONON_INPUT, message, inputs)


def test_phonon_single_gamma(tmp_path, gpumd_command):
    inputs = _write_inputs(tmp_path, np.diag([30, 30, 30]))
    run_dir = inputs['model.xyz'].parent
    (run_dir / 'kpoints.in').write_text('\n# Gamma point\n0 -0.0 0 Center\n\n')
    (run_dir / 'run.in').write_text(PHONON_INPUT)
    subprocess.run([gpumd_command], cwd=run_dir, check=True, timeout=120,
                   env={**os.environ, **resolve_device_environment(None)})
    modes = np.fromfile(run_dir / 'eigenvector.out', dtype=np.float32)
    assert modes.size == 6 + 6 * 6 and np.isfinite(modes).all()


@pytest.mark.parametrize('cutoff', ['', ' 4.125'], ids=['default', 'custom'])
def test_change_box_phonon_dispersion(tmp_path, gpumd_command, cutoff):
    (tmp_path / 'model.xyz').write_text(
        '1\nLattice="4.25 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\nAr 1.0625 15 15 39.948 0 0 0\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n0.01032 3.405 4.125\n')
    (tmp_path / 'kpoints.in').write_text('0 0 0 G\n0.5 0 0 X\n')
    (tmp_path / 'run.in').write_text(
        'replicate 7 1 1\n' + POTENTIAL + f'change_box -1.75 0 0\ncompute_phonon 0.005{cutoff}\n')
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    matrix = np.loadtxt(tmp_path / 'D.out')
    assert matrix.shape == (303, 6)
    dxx = matrix[::3, 0] + 1j * matrix[::3, 3]
    spacing = 4.0
    u = (3.405 / spacing)**6
    spring = 24 * 0.01032 * u * (26 * u - 7) / spacing**2
    expected = 2 * spring * (1 - np.cos(np.linspace(0, np.pi, 101))) / 39.948
    np.testing.assert_allclose(dxx, expected, rtol=1e-3, atol=1e-7)
