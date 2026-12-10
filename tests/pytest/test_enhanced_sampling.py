"""Independent distance-CV and harmonic-bias check through the public action."""
import subprocess

import numpy as np
import pytest

from tests.common.post_checks import read_extxyz

pytestmark = pytest.mark.fast


def test_distance_harmonic_bias(tmp_path, gpumd_command):
    # Minimum image from atom 0 to atom 1 is (-3,0,0) A. All ordinary LJ
    # pair distances exceed the 2 A cutoff. The bias is thus the only force.
    (tmp_path / 'model.xyz').write_text(
        '4\nLattice="16 0 0 0 16 0 0 0 16" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        'Ar 1 4 4\nAr 14 4 4\nAr 8 9 4\nAr 8 4 10\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1.0 1.0 2.0\n')
    (tmp_path / 'bias.in').write_text(
        'output bias.out 1\nstart fresh\ncv r distance atoms 0 1 pbc on\n'
        'bias restraint harmonic arg r center 2 kappa 2\n')
    (tmp_path / 'run.in').write_text(
        'potential potential.txt\nvelocity 100 seed 20261210\nensemble nve\n'
        'time_step 0\nenhanced_sampling bias.in\n'
        'dump_xyz 1 state.xyz precision double force potential virial\nrun 1\n')
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = np.loadtxt(tmp_path / 'bias.out', ndmin=2)
    assert rows.shape == (2, 17) and np.isfinite(rows).all()
    np.testing.assert_array_equal(rows[:, 0], [0, 1])
    expected = [3., 1., 2., 2., 1., 0., 1., -6.] + [0.] * 8
    np.testing.assert_allclose(rows[:, 1:], [expected, expected], rtol=0, atol=1e-10)
    frames = read_extxyz(tmp_path / 'state.xyz')
    assert len(frames) == 1
    arrays = frames[0]['arrays']
    np.testing.assert_allclose(arrays['forces'], [[-2,0,0], [2,0,0], [0,0,0], [0,0,0]],
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(arrays['energy_atom'], np.full(4, .25), rtol=0, atol=1e-10)
    np.testing.assert_allclose(arrays['virial'].sum(axis=0), [-6.,0,0,0,0,0,0,0,0],
                               rtol=0, atol=1e-10)
