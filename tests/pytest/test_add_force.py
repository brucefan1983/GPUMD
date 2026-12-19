"""External forces on noninteracting atoms with interleaved group labels."""

import subprocess

import numpy as np
import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


@pytest.mark.parametrize('components', ['x', 'y', 'z', 'xyz'])
def test_group_table(tmp_path, gpumd_command, components):
    (tmp_path / 'lj.txt').write_text('lj 1 Ar\n1 1 2\n')
    (tmp_path / 'model.xyz').write_text(
        '3\nLattice="12 0 0 0 12 0 0 0 12" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\n'
        'Ar 1 1 1 40 0 0 0 0 1\n'
        'Ar 5 1 1 40 0 0 0 0 0\n'
        'Ar 9 1 1 40 0 0 0 0 1\n'
    )
    samples = np.array([[1, -2], [3, 2], [-1, 4]])
    direction = np.array([1, 2, 3]) if components == 'xyz' else np.eye(3)['xyz'.index(components)]
    rows = np.kron(samples, direction) if components == 'xyz' else samples
    np.savetxt(tmp_path / 'f.dat', rows, header=f'3 2 2 {components}', comments='')

    # Split halfway between samples, then remove the force for the final run.
    dump = 'dump_xyz 1 out.xyz precision double velocity force\n'
    (tmp_path / 'run.in').write_text(
        'potential lj.txt\ntime_step 1\nensemble nve\n'
        f'add_force 1 all table f.dat\n{dump}run 1\n'
        f'ensemble nve\nadd_force 1 all table f.dat offset 1\n{dump}run 3\n'
        f'ensemble nve\n{dump}run 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = (tmp_path / 'out.xyz').read_text().splitlines()
    data = np.loadtxt([s for i, s in enumerate(lines) if i % 5 >= 2], usecols=range(4, 10))
    data = data.reshape(5, 3, 6)

    weights = np.array([[1, -2], [2, 0], [3, 2], [1, 3], [-1, 4]])
    forces = weights[:, [1, 0, 1], None] * direction
    np.testing.assert_allclose(data[:4, :, 3:], forces[1:], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data[4, :, 3:], 0)
    # Velocity Verlet includes the initial force and both half kicks at the split.
    kicks = (forces[:-1] + forces[1:]) / (2 * 40 * 10.18051**2)
    np.testing.assert_allclose(data[:4, :, :3], kicks.cumsum(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(data[4, :, :3], data[3, :, :3], rtol=0, atol=1e-12)


@pytest.mark.parametrize('table, error', [
    ('2 2 1 z\n', 'group count'),
    ('2 3 0 z\n', 'interval'),
    ('2 3 1 xy\n', 'Expected x, y, z or xyz'),
    ('2 3 1 z\n0 1 2\n', 'f.dat at frame 1'),
    ('2 3 1 z\n0 nan 2\n0 0 0\n', 'Invalid force in f.dat at frame 0'),
    ('2 3 1 z\n0 1 2\n0 0 0\n1', 'Extra data in f.dat'),
    ('2 3 0.5 z\n0 1 2\n0 0 0\n', 'must cover the run'),
])
def test_invalid_group_table(tmp_path, gpumd_command, table, error):
    (tmp_path / 'f.dat').write_text(table)
    run = POTENTIAL + 'velocity 300 seed 7\ntime_step 1\nensemble nve\nadd_force 0 all table f.dat\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, error, CU_INPUTS)


@pytest.mark.parametrize('setup', ['ensemble nve\ntime_step 1 0.01', 'ensemble pimd 2 300 300 100'])
def test_group_table_compatibility(tmp_path, gpumd_command, setup):
    run = POTENTIAL + f'velocity 300 seed 7\nadd_force 0 all table f.dat\n{setup}\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, 'classical MD with a fixed time step', CU_INPUTS)
