"""External forces on noninteracting atoms with interleaved group labels."""

import subprocess

import numpy as np
import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


DUMP = 'dump_xyz 1 out.xyz precision double velocity force\n'


def _run(tmp_path, gpumd_command, commands):
    (tmp_path / 'lj.txt').write_text('lj 1 Ar\n1 1 2\n')
    (tmp_path / 'model.xyz').write_text(
        '3\nLattice="12 0 0 0 12 0 0 0 12" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\n'
        'Ar 1 1 1 40 0 0 0 0 1\n'
        'Ar 5 1 1 40 0 0 0 0 0\n'
        'Ar 9 1 1 40 0 0 0 0 1\n'
    )
    (tmp_path / 'run.in').write_text('potential lj.txt\ntime_step 1\nensemble nve\n' + commands)
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = (tmp_path / 'out.xyz').read_text().splitlines()
    data = np.loadtxt([s for i, s in enumerate(lines) if i % 5 >= 2], usecols=range(4, 10))
    return data.reshape(-1, 3, 6)


def test_periodic_file_named_table(tmp_path, gpumd_command):
    (tmp_path / 'table').write_text('2\n1 0 0\n2 0 0\n')
    data = _run(tmp_path, gpumd_command, f'add_force 1 1 0 3 0\nadd_force 1 1 table\n{DUMP}run 2\n')
    np.testing.assert_array_equal(data[:, 1, 3:], 0)
    np.testing.assert_array_equal(data[:, 0, 3:], [[2, 3, 0], [1, 3, 0]])
    np.testing.assert_array_equal(data[:, 2, 3:], data[:, 0, 3:])


def test_overlapping_tables(tmp_path, gpumd_command):
    (tmp_path / 'all.dat').write_text('2 2 1 z\n0 0\n2 3\n')
    (tmp_path / 'one.dat').write_text('2 1 1 z\n0\n-1\n')
    data = _run(tmp_path, gpumd_command,
                f'add_force 1 all table all.dat\nadd_force 1 0 table one.dat\n{DUMP}run 1\n')
    np.testing.assert_array_equal(data[0, :, 5], [3, 1, 3])


@pytest.mark.parametrize('group', ['all', '1'])
@pytest.mark.parametrize('components', ['x', 'y', 'z', 'xyz'])
def test_group_table(tmp_path, gpumd_command, group, components):
    samples = np.array([[1, -2], [3, 2], [-1, 4]])
    if group == '1':
        samples = samples[:, 1:]
    direction = np.array([1, 2, 3]) if components == 'xyz' else np.eye(3)['xyz'.index(components)]
    rows = np.kron(samples, direction) if components == 'xyz' else samples
    np.savetxt(tmp_path / 'f.dat', rows, header=f'3 {samples.shape[1]} 2 {components}', comments='')

    # Split halfway between samples, then remove the force for the final run.
    command = f'add_force 1 {group} table f.dat'
    data = _run(
        tmp_path, gpumd_command,
        f'{command}\n{DUMP}run 1\n'
        f'ensemble nve\n{command} offset 1\n{DUMP}run 3\n'
        f'ensemble nve\n{DUMP}run 1\n'
    )
    assert data.shape == (5, 3, 6)

    weights = np.array([[1, -2], [2, 0], [3, 2], [1, 3], [-1, 4]])
    if group == '1':
        weights[:, 0] = 0
    forces = weights[:, [1, 0, 1], None] * direction
    np.testing.assert_allclose(data[:4, :, 3:], forces[1:], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data[4, :, 3:], 0)
    # Velocity Verlet includes the initial force and both half kicks at the split.
    kicks = (forces[:-1] + forces[1:]) / (2 * 40 * 10.18051**2)
    np.testing.assert_allclose(data[:4, :, :3], kicks.cumsum(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(data[4, :, :3], data[3, :, :3], rtol=0, atol=1e-12)


@pytest.mark.parametrize('group, table, error', [
    ('all', '2 1 1 z\n0\n1\n', 'group count'),
    ('1', '2 3 1 z\n0 1 2\n0 0 0\n', 'group count'),
    ('all', '2 3 0 z\n', 'interval'),
    ('all', '2 3 1 xy\n', 'Expected x, y, z or xyz'),
    ('all', '2 3 1 z\n0 1 2\n', 'f.dat at frame 1'),
    ('all', '2 3 1 z\n0 nan 2\n0 0 0\n', 'Invalid force in f.dat at frame 0'),
    ('all', '2 3 1 z\n0 1 2\n0 0 0\n1', 'Extra data in f.dat'),
    ('all', '2 3 0.5 z\n0 1 2\n0 0 0\n', 'must cover the run'),
])
def test_invalid_group_table(tmp_path, gpumd_command, group, table, error):
    (tmp_path / 'f.dat').write_text(table)
    run = POTENTIAL + 'velocity 300 seed 7\ntime_step 1\nensemble nve\n'
    run += f'add_force 0 {group} table f.dat\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, error, CU_INPUTS)


@pytest.mark.parametrize('args, error', [
    ('1 table f.dat offset -1', 'offset'),
    ('1 table f.dat offset 0.5', 'must cover the run'),
    ('-1 table f.dat', 'group id'),
    ('all 1 0 0', 'group id'),
])
def test_invalid_selection_or_offset(tmp_path, gpumd_command, args, error):
    (tmp_path / 'f.dat').write_text('2 1 1 z\n0\n1\n')
    run = POTENTIAL + f'velocity 300 seed 7\ntime_step 1\nensemble nve\nadd_force 0 {args}\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, error, CU_INPUTS)


@pytest.mark.parametrize('group', ['all', '1'])
@pytest.mark.parametrize('setup', ['ensemble nve\ntime_step 1 0.01', 'ensemble pimd 2 300 300 100'])
def test_group_table_compatibility(tmp_path, gpumd_command, group, setup):
    run = POTENTIAL + f'velocity 300 seed 7\nadd_force 0 {group} table f.dat\n{setup}\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, 'classical MD with a fixed time step', CU_INPUTS)
