"""Model-file neighbor limits in both NEP box paths and between candidate-list rebuilds."""

import os
import re
import subprocess

import numpy as np
import pytest

from input_validation_helpers import POTENTIAL, REPO_ROOT, assert_rejected_input
from tests.common.runtime import resolve_device_environment


pytestmark = pytest.mark.fast
CARBON = REPO_ROOT / 'potentials/nep/C_2022_NEP4.txt'


def _execute(tmp_path, gpumd_command, xyz, commands, model):
    (tmp_path / 'potential.txt').write_text(model)
    (tmp_path / 'model.xyz').write_text(xyz)
    (tmp_path / 'run.in').write_text(commands)
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    log = result.stdout + result.stderr
    assert not re.search(r'CUDA Error:|HIP Error:|Neighbor List Error:', log), log
    return result, log


def _run(tmp_path, gpumd_command, xyz, commands, radial, angular, overflow):
    model = CARBON.read_text()
    assert 'cutoff 4.2 3.7 80 47' in model
    model = model.replace('cutoff 4.2 3.7 80 47', f'cutoff 4.2 3.7 {radial} {angular}')
    result, log = _execute(tmp_path, gpumd_command, xyz, commands, model)
    if overflow is None:
        assert result.returncode == 0, log
        thermo = np.loadtxt(tmp_path / 'thermo.out')
        assert thermo.size and np.isfinite(thermo).all()
        return
    limit = radial if overflow == 'radial' else angular
    assert result.returncode == 1 and 'Input Error:' in result.stderr, log
    assert re.search(rf'NEP {overflow} neighbor count for atom \d+ is {limit + 1}, '
                     rf'exceeding the model limit of {limit}\.', result.stderr), log


@pytest.mark.parametrize('replicate', ['', 'replicate 4 4 4\n'], ids=['small', 'large'])
@pytest.mark.parametrize('radial, angular, overflow', [
    (46, 34, None), (45, 34, 'radial'), (46, 33, 'angular'),
])
def test_nep_neighbor_limits(tmp_path, gpumd_command, replicate, radial, angular, overflow):
    a = 3.567
    xyz = f'8\nLattice="{a} 0 0 0 {a} 0 0 0 {a}" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
    for site in ((0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0)):
        for offset in (0, 1):
            xyz += 'C ' + ' '.join(str(a * (x + offset) / 4) for x in site) + '\n'
    commands = (replicate + POTENTIAL + 'velocity 300 seed 42\ntime_step 0\n'
                'ensemble nve\ndump_thermo 1\nrun 1\n')
    _run(tmp_path, gpumd_command, xyz, commands, radial, angular, overflow)
    if overflow is None:
        counts = (tmp_path / 'neighbor.out').read_text()
        assert 'radial(max=46,actual=46), angular(max=34,actual=34)' in counts


@pytest.mark.parametrize('shift', [0, 96])
def test_nep_small_box_translation(tmp_path, gpumd_command, shift):
    xyz = ('3\nLattice="128 0 0 0 8 0 0 0 16" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
           f'C {2.5 + shift} 3 3\nC {4.000002 + shift} 3 3\nC {8.2 + shift} 3 3\n')
    commands = POTENTIAL + 'velocity 300 seed 42\ntime_step 0\nensemble nve\ndump_thermo 1\nrun 1\n'
    _run(tmp_path, gpumd_command, xyz, commands, 2, 1, None)
    counts = (tmp_path / 'neighbor.out').read_text()
    assert 'radial(max=2,actual=2), angular(max=1,actual=1)' in counts


def test_nep_mic_precision_across_box_sizes(tmp_path, gpumd_command):
    xyz = ('4\nLattice="2048 0 0 0 4.125 0 1.5 0 20" pbc="T T F" '
           'Properties=species:S:1:pos:R:3:vel:R:3\n'
           'C 0.5 2 2 0 0 0\nC 2047.26544 2.1 2.25 0 0 0\n'
           'C 100.5 2 12 0 0 0\nC 99.26544 2.1 12.25 0 0 0\n')
    results = []
    for copies in (1, 4):
        path = tmp_path / str(copies)
        path.mkdir()
        replicate = '' if copies == 1 else f'replicate 1 {copies} 1\n'
        commands = (replicate + POTENTIAL + 'time_step 0\nensemble nve\ndump_thermo 1\n'
                    'dump_xyz 1 state.xyz force potential virial precision double\nrun 1\n')
        _run(path, gpumd_command, xyz, commands, 3, 1, None)
        counts = (path / 'neighbor.out').read_text()
        assert 'radial(max=3,actual=3), angular(max=1,actual=1)' in counts
        values = np.loadtxt(path / 'state.xyz', skiprows=2, usecols=range(4, 17))
        assert values.shape == (4 * copies, 13) and np.isfinite(values).all()
        pairs = values.reshape(copies, 4, 13)
        np.testing.assert_allclose(pairs[:, :2], pairs[:, 2:], rtol=0, atol=1e-5)
        results.append(values)
    small, large = results
    np.testing.assert_allclose(large, np.tile(small, (4, 1)), rtol=1e-5, atol=3e-5)


@pytest.mark.parametrize('kind, left, right, radial, angular_count', [
    ('radial', 6, 14.25, 1, 0),
    ('angular', 6.5, 13.75, 2, 1),
])
def test_nep_neighbor_overflow_with_reused_candidates(
        tmp_path, gpumd_command, kind, left, right, radial, angular_count):
    xyz = ('3\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:vel:R:3 pbc="T T T"\n'
           f'C {left} 10 10 0 0 0\nC 10 10 10 0 0 0\nC {right} 10 10 -0.1 0 0\n')
    commands = POTENTIAL + 'time_step 1\nensemble nve\nrun 1\n'
    _run(tmp_path, gpumd_command, xyz, commands, radial, 1, kind)
    counts = (tmp_path / 'neighbor.out').read_text()
    assert f'radial(max={radial},actual={radial}), angular(max=1,actual={angular_count})' in counts


@pytest.mark.parametrize('output', ['', 'dump_cg 1 0\ndump_thermo 1\n'], ids=['silent', 'sampled'])
def test_nep_small_box_overflow_at_run_boundary(tmp_path, gpumd_command, output):
    xyz = ('3\nLattice="20 0 0 0 8 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1\n'
           'C 6 4 10 0 0 0 0\nC 10 4 10 0 0 0 1\nC 14.25 4 10 -0.1 0 0 1\n')
    if output:
        (tmp_path / 'bead_name.txt').write_text('C\nC\nC\n')
    commands = (POTENTIAL + 'time_step 0\nensemble nve\ndump_thermo 1\nrun 1\n'
                f'time_step 1\nensemble nve\n{output}run 1\n'
                'ensemble nve\ndump_xyz 1 next.xyz\nrun 1\n')
    _run(tmp_path, gpumd_command, xyz, commands, 1, 1, 'radial')
    assert np.loadtxt(tmp_path / 'thermo.out', ndmin=2).shape == (1, 18)
    if output:
        assert not (tmp_path / 'train.xyz').read_bytes()
    assert not (tmp_path / 'next.xyz').exists()


@pytest.mark.parametrize('lattice', [
    '5 5 0 5 5.0000001 0 0 0 5',
    '1e-39 0 0 0 5 0 0 0 5',
])
def test_nep_expanded_box_double_precision(tmp_path, gpumd_command, lattice):
    xyz = (f'2\nLattice="{lattice}" pbc="F F T" Properties=species:S:1:pos:R:3:vel:R:3\n'
           'C 0 0 1 0 0 0\nC 0 0 2 0 0 0\n')
    commands = POTENTIAL + 'time_step 0\nensemble nve\ndump_thermo 1\nrun 1\n'
    _run(tmp_path, gpumd_command, xyz, commands, 2, 1, None)
    counts = (tmp_path / 'neighbor.out').read_text()
    assert 'radial(max=2,actual=2), angular(max=1,actual=1)' in counts


@pytest.mark.parametrize('lattice, error', [
    ('5 5 0 5 5 0 0 0 5', 'cell volume must be finite and nonzero.'),
    ('1e-200 0 0 0.1 1e-110 0 0 0 1e4', 'inverse cell matrix must be finite.'),
])
def test_nep_invalid_expanded_box(tmp_path, gpumd_command, lattice, error):
    (tmp_path / 'model.xyz').write_text(
        f'2\nLattice="{lattice}" pbc="F F T" Properties=species:S:1:pos:R:3:vel:R:3\n'
        'C 0 0 1 0 0 0\nC 0 0 2 0 0 0\n')
    assert_rejected_input(tmp_path, gpumd_command, POTENTIAL + 'time_step 0\nensemble nve\nrun 1\n',
                          error, {'potential.txt': CARBON})


@pytest.mark.parametrize('length, x, vx, error', [
    (8, 1e39, 0, 'Non-finite position for atom 0.'),
    (8, 5, 1e307, 'Non-finite position for atom 0.'),
    (20, 5, 1e307, 'Non-finite position in cell list.'),
], ids=['first-small', 'runaway-small', 'runaway-large'])
def test_nep_nonfinite_position(tmp_path, gpumd_command, length, x, vx, error):
    (tmp_path / 'model.xyz').write_text(
        f'2\nLattice="{length} 0 0 0 {length} 0 0 0 {length}" pbc="F T T" '
        f'Properties=species:S:1:pos:R:3:vel:R:3\nC {x} 5 5 {vx} 0 0\nC 6.42 5 5 0 0 0\n')
    assert_rejected_input(tmp_path, gpumd_command, POTENTIAL + 'time_step 20\nensemble nve\nrun 1\n',
                          error, {'potential.txt': CARBON},
                          expected_outputs=('neighbor.out',) if vx else ())


@pytest.mark.parametrize('commands', [
    'ensemble nve\nelectron_stop stop.txt\n',
    'ensemble nve\ndump_shock_nemd interval 1 bin_size 30\n',
    'ensemble ttm 0 0 1.0 1.0 0.005 0.02 0.0 100.0 2 2 2 300 ttm_out_interval 1\n',
], ids=['electron_stop', 'dump_shock_nemd', 'ttm'])
def test_nep_nonfinite_after_force(tmp_path, gpumd_command, commands):
    xyz = ('2\nLattice="20 0 0 0 8 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1\n'
           'C 5 4 5 0 0 0 0\nC 5 4 5 0 0 0 0\n')
    if 'electron_stop' in commands:
        (tmp_path / 'stop.txt').write_text('2 1 2\n1\n1\n')
    result, log = _execute(tmp_path, gpumd_command, xyz,
                           POTENTIAL + 'time_step 1\n' + commands + 'run 1\n', CARBON.read_text())
    assert result.returncode == 1 and 'Input Error:' in result.stderr, log
    assert re.search(r'Non-finite position for atom [01]\.', result.stderr), log
    assert 'radial(max=80,actual=1)' in (tmp_path / 'neighbor.out').read_text()
    if 'dump_shock_nemd' in commands:
        assert not (tmp_path / 'temperature_hist.txt').read_bytes()
    if 'ensemble ttm' in commands:
        snapshots = (tmp_path / 'ttm_electron_temperature.out').read_text()
        assert re.findall(r'^# step (\d+)$', snapshots, re.M) == ['0']


@pytest.mark.parametrize('model', ['qnep3', 'nep_vdw', 'qnep3_vdw'])
def test_nep_pppm_nonfinite_position(tmp_path, gpumd_command, model):
    potential = REPO_ROOT / f'tests/regression/gpumd/fixtures/potentials/t10_{model}.txt'
    xyz = ('2\nLattice="10 0 0 0 10 0 0 0 10" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n'
           'H 3 4 5 1e307 0 0\nO 5 4 5 0 0 0\n')
    commands = POTENTIAL + 'kspace pppm\ntime_step 20\nensemble nve\ndump_restart 1\nrun 1\n'
    result, log = _execute(tmp_path, gpumd_command, xyz, commands, potential.read_text())
    assert result.returncode == 1 and 'Input Error:' in result.stderr, log
    assert 'Non-finite position for atom 0.' in result.stderr, log
    assert 'PPPM' in result.stdout and 'mesh:' in result.stdout, log
    assert not (tmp_path / 'restart.xyz').exists()


@pytest.mark.parametrize('width', [5, 16])
def test_nep_hessian_long_axis(tmp_path, gpumd_command, width):
    matrices = []
    for height in (16, 128):
        path = tmp_path / str(height)
        path.mkdir()
        (path / 'potential.txt').write_bytes(CARBON.read_bytes())
        (path / 'model.xyz').write_text(
            f'3\nLattice="{width} 0 0 0 16 0 0 0 {height}" pbc="T T T" '
            'Properties=species:S:1:pos:R:3\nC 1 2 2\nC 3 3.5 2.25\nC 2.5 2 2\n')
        (path / 'run.in').write_text(POTENTIAL + 'compute_hessian analytic\n')
        result = subprocess.run(
            [gpumd_command], cwd=path, capture_output=True, text=True, timeout=120,
            env={**os.environ, **resolve_device_environment(None)},
        )
        assert result.returncode == 0, result.stdout + result.stderr
        matrix = np.loadtxt(path / 'hessian.out')
        assert matrix.shape == (9, 9) and np.isfinite(matrix).all() and np.any(matrix)
        matrices.append(matrix)
    np.testing.assert_allclose(*matrices, rtol=1e-5, atol=1e-5)


def test_d3_expanded_box_resize(tmp_path, gpumd_command):
    results = []
    for width, height in ((4, 16), (8, 128)):
        path = tmp_path / str(width)
        path.mkdir()
        xyz = (f'2\nLattice="{width} 0 0 0 16 0 0 0 {height}" pbc="T T F" '
               'Properties=species:S:1:pos:R:3:vel:R:3\n'
               f'C {width / 8} 2 2 0 0 0\nC {3 * width / 8} 3.5 2.25 0 0 0\n')
        commands = POTENTIAL + 'dftd3 pbe 6 4\ntime_step 0\n'
        if width == 8:
            commands += 'ensemble nve\nrun 1\nchange_box -4 0 0\n'
        commands += ('ensemble nve\ndump_thermo 1\n'
                     'dump_xyz 1 state.xyz force potential virial precision double\nrun 1\n')
        _run(path, gpumd_command, xyz, commands, 80, 47, None)
        values = np.loadtxt(path / 'state.xyz', skiprows=2, usecols=range(1, 17))
        assert values.shape == (2, 16) and np.isfinite(values).all()
        results.append(values)
    np.testing.assert_allclose(*results, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('zbl, mixed, invalid_pair', [
    ('1 3', None, None), ('1 3.01', None, 'C-C'),
    ('1 4 1', None, None), ('1 4 2', None, 'C-C'),
    ('0 0', 3.5, None), ('0 0', 3.51, 'C-Si'),
])
def test_nep_zbl_angular_cutoff(tmp_path, gpumd_command, zbl, mixed, invalid_pair):
    model = (
        'nep 2 C Si\nformat_version 1\nmodel nep\ncutoff 5 3 5 4 100 80\n'
        'n_max 2 2\nbasis_size 2 2\nl_max 3 0 0\nann 8 0\nenergy_reference 0 0\n'
        f'zbl {zbl}\n@ parameters 297\n' + '0.05\n' * 297 + '@ q_scaler 12\n' + '1\n' * 12
    )
    if mixed is not None:
        model += '@ zbl_parameters 30\n'
        for outer in (3, mixed, 4):
            model += f'1\n{outer}\n' + '0.1\n1\n' * 4
    (tmp_path / 'potential.txt').write_text(model)
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:vel:R:3\n'
        'C 10 10 10 0 0 0\nSi 12 10 10 0 0 0\n')
    (tmp_path / 'run.in').write_text(POTENTIAL + 'time_step 0\nensemble nve\nrun 1\n')
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    log = result.stdout + result.stderr
    if invalid_pair:
        assert result.returncode == 1 and f'outer ZBL cutoff for {invalid_pair}' in log, log
    else:
        assert result.returncode == 0, log


@pytest.mark.parametrize('mode', ['sum', 'average'])
@pytest.mark.parametrize('first', [False, True])
def test_shared_nep_list_checks_each_model(tmp_path, gpumd_command, mode, first):
    xyz = ('3\nLattice="24 0 0 0 24 0 0 0 24" pbc="T T T" Properties=species:S:1:pos:R:3\n'
           'C 10 10 10\nC 11.5 10 10\nC 13 10 10\n')
    (tmp_path / 'other.txt').write_bytes(CARBON.read_bytes())
    other = 'potential other.txt\n'
    commands = POTENTIAL + other if first else other + POTENTIAL
    commands += (f'potential_mode {mode}\nvelocity 300 seed 42\ntime_step 0\n'
                 'ensemble nve\ndump_thermo 1\nrun 1\n')
    _run(tmp_path, gpumd_command, xyz, commands, 2, 1, 'angular')
