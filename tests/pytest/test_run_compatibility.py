"""Run-level compatibility contracts through the GPUMD executable."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import MODELS_DIR, STRUCTURES_DIR
from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


REPO_ROOT = Path(__file__).resolve().parents[2]
CU_SETUP = 'replicate 3 3 3\n' + POTENTIAL + 'velocity 300 seed 20260916\ntime_step 0.1\n'
NVT = 'ensemble nvt_ber 300 300 100\n'
NVE = 'ensemble nve\n'
PIMD = 'ensemble pimd 2 300 300 100\n'
ADAPTIVE_CASES = REPO_ROOT / 'tests/pytest/fixtures/rejections/adaptive_time_step'

REFERENCE_ACTIONS = [
    ('compute_hac 1 3 1', 'hac.out'),
    ('compute_viscosity 1 3', 'viscosity.out'),
    ('compute_ic 1 3 0 1', 'ic.out'),
]
HNEMD_ACTIONS = [
    'compute_hnemd 1 0.00001 0 0',
    'compute_hnema 1 1 0.00001 0 0 1 1 bin_size 1',
    'compute_hnemdec 0 1 0.00001 0 0',
]


def _execute(tmp_path, gpumd_command, run_input, inputs=CU_INPUTS):
    for name, source in inputs.items():
        shutil.copyfile(source, tmp_path / name)
    (tmp_path / 'run.in').write_text(run_input)
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    return result


def _assert_success(result):
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_error(result, message):
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stderr, result.stdout + result.stderr


@pytest.mark.parametrize('action', [a for a, _ in REFERENCE_ACTIONS] + HNEMD_ACTIONS)
def test_transport_without_reference_temperature(tmp_path, gpumd_command, action):
    assert_rejected_input(
        tmp_path, gpumd_command, CU_SETUP + NVE + action + '\nrun 6\n',
        action.split()[0] + ' requires a valid reference temperature', CU_INPUTS,
    )


@pytest.mark.parametrize('action,output', REFERENCE_ACTIONS)
def test_reference_temperature_retained_across_nve_runs(tmp_path, gpumd_command, action, output):
    # The target temperature is established by NVT; a second NVE must not clear it.
    run = CU_SETUP + NVT + 'run 4\n' + (NVE + action + '\nrun 6\n') * 2
    _assert_success(_execute(tmp_path, gpumd_command, run))
    values = np.loadtxt(tmp_path / output, ndmin=2)
    assert values.shape[0] == 6
    assert np.isfinite(values).all()


@pytest.mark.parametrize('action', ['compute_viscosity 1 3', 'compute_ic 1 3 0 1'])
def test_nep_spin_rejects_unsupported_transport(tmp_path, gpumd_command, action):
    from spin_fixtures import FIXTURE

    inputs = {
        'model.xyz': FIXTURE / 'model_large_box.xyz',
        'potential.txt': FIXTURE / 'c3l2s2_fege.nep',
    }
    run = POTENTIAL + 'velocity 300 seed 20260916\ntime_step 0.01\n'
    run += 'ensemble nvt_sib 300 300 100 lattice on alpha 0\nrun 4\n'
    run += 'ensemble nve_sib lattice on alpha 0\n' + action + '\nrun 6\n'
    assert_rejected_input(
        tmp_path, gpumd_command, run,
        'NEP-spin does not support command ' + action.split()[0] + '.', inputs,
    )


@pytest.mark.parametrize('action', [a for a, _ in REFERENCE_ACTIONS] + HNEMD_ACTIONS + [
    'compute_msd 1 3', 'compute_sdc 1 3', 'compute_dos 1 3 400',
    'compute_shc 1 100 0 10 100', 'compute_gkma 1 1 1 bin_size 1',
])
def test_adaptive_time_step_incompatible_measurement(tmp_path, gpumd_command, action):
    # Put the time-step command after the Action to exercise order-independent validation.
    run = CU_SETUP + NVT + action + '\ntime_step 0.1 0.00001\nrun 100\n'
    assert_rejected_input(
        tmp_path, gpumd_command, run,
        action.split()[0] + ' requires a fixed time step.', CU_INPUTS,
    )


def test_adaptive_time_step_rejects_dpdt(tmp_path, gpumd_command):
    inputs = {
        'model.xyz': STRUCTURES_DIR / 'BaTiO3-nat40-rattled.xyz',
        'potential.txt': MODELS_DIR / 'qnep_mode1_BaTiO3.txt',
    }
    run = 'replicate 3 3 3\n' + POTENTIAL + 'kspace ewald\nvelocity 300 seed 20260918\n'
    run += NVE + 'compute_dpdt 1\ntime_step 0.2 0.005\nrun 1\n'
    assert_rejected_input(
        tmp_path, gpumd_command, run, 'compute_dpdt requires a fixed time step.', inputs,
    )


@pytest.mark.parametrize('case', ['adaptive_npt_mttk', 'adaptive_npt_qtb',
                                  'adaptive_nphug', 'adaptive_msst'])
def test_adaptive_time_step_incompatible_ensemble(tmp_path, gpumd_command, case):
    # These inputs previously ran with stale integration step sizes. Keep the
    # original inputs as rejection tests rather than comparing incorrect trajectories.
    assert_rejected_input(
        tmp_path, gpumd_command, (ADAPTIVE_CASES / (case + '.in')).read_text(),
        'Adaptive time stepping is not supported by MTTK, NPT-QTB, NPHug, or MSST.',
        CU_INPUTS,
    )


@pytest.mark.parametrize('time_step', ['', 'time_step 0.1 0.00001\ntime_step 0.1\n'])
def test_plain_nve_and_fixed_step_msd(tmp_path, gpumd_command, time_step):
    # A reference temperature is not required for ordinary NVE or MSD.
    run = CU_SETUP + time_step + NVE + 'compute_msd 1 3\nrun 6\n'
    _assert_success(_execute(tmp_path, gpumd_command, run))
    values = np.loadtxt(tmp_path / 'msd.out', ndmin=2)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[:, 0], np.arange(3) * 0.0001, atol=1e-10)


@pytest.mark.parametrize('ensemble', [PIMD, 'ensemble rpmd 2\n', 'ensemble trpmd 2\n'])
def test_pimd_fixed_group(tmp_path, gpumd_command, ensemble):
    # RPMD and TRPMD require a previously initialized ring polymer.
    setup = '' if ensemble == PIMD else PIMD + 'run 2\n'
    run = CU_SETUP + setup + ensemble + 'fix 0 0\nrun 1\n'
    _assert_error(_execute(tmp_path, gpumd_command, run),
                  'fix is incompatible with PIMD, RPMD, and TRPMD within a run.')


@pytest.mark.parametrize('ensemble', ['nvt_lan', 'nvt_bao'])
@pytest.mark.parametrize('with_fix', [False, True])
def test_global_langevin_fixed_group(tmp_path, gpumd_command, ensemble, with_fix):
    run = CU_SETUP + f'ensemble {ensemble} 300 300 100\n'
    if with_fix:
        assert_rejected_input(
            tmp_path, gpumd_command, run + 'fix 0 0\nrun 1\n',
            'fix is incompatible with nvt_lan and nvt_bao within a run.', CU_INPUTS,
        )
    else:
        _assert_success(_execute(tmp_path, gpumd_command, run + 'run 1\n'))


def test_local_langevin_fixed_group(tmp_path, gpumd_command):
    # Group 0 is fixed; groups 1 and 2 are the heat source and sink.
    run = CU_SETUP + 'ensemble heat_lan 300 100 10 1 2\nfix 0 0\nrun 2\n'
    _assert_success(_execute(tmp_path, gpumd_command, run))


def test_change_box_with_retained_beads(tmp_path, gpumd_command):
    run = CU_SETUP + PIMD + 'run 2\nchange_box 0.1\n' + PIMD + 'run 1\n'
    _assert_error(_execute(tmp_path, gpumd_command, run),
                  'change_box is not supported while PIMD bead coordinates exist.')


@pytest.mark.parametrize('hnemd', HNEMD_ACTIONS[:2])
@pytest.mark.parametrize('force_first', [False, True])
def test_hnemd_and_other_force(tmp_path, gpumd_command, hnemd, force_first):
    actions = ['add_force 0 0 0.1 0 0', hnemd]
    if not force_first:
        actions.reverse()
    run = CU_SETUP + NVT + '\n'.join(actions) + '\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run,
                          'add_force is incompatible with HNEMD/HNEMA within a run.', CU_INPUTS)


def _write_grouped_atoms(path, rows, grouping_count):
    path.write_text(
        f'{len(rows)}\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        f'Properties=species:S:1:pos:R:3:group:I:{grouping_count}\n'
        + '\n'.join(rows) + '\n'
    )


@pytest.mark.parametrize('selection,allowed', [('', False), (' group 1 0', False),
                                               (' group 0 1', True), (' group 0 0', True)])
def test_canonical_mc_respects_fixed_group(tmp_path, gpumd_command, selection, allowed):
    # Two distinct grouping methods: group (1, 0) intersects both the fixed and
    # mobile groups, even though its grouping method differs from that of fix.
    _write_grouped_atoms(tmp_path / 'model.xyz', [
        'Cu 5 5 5 0 0', 'Ni 7.5 5 5 0 1',
        'Cu 15 15 15 1 0', 'Ni 17.5 15 15 1 0',
    ], 2)
    potential = REPO_ROOT / 'potentials/nep/Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt'
    run = POTENTIAL + 'velocity 300 seed 20260916\ntime_step 0.1\n' + NVT
    run += f'fix 0 0\nmc canonical 1 1 300 300{selection}\nrun 2\n'
    result = _execute(tmp_path, gpumd_command, run, {'potential.txt': potential})
    if allowed:
        _assert_success(result)
    else:
        _assert_error(result, 'mc canonical cannot exchange fixed and mobile atoms within a run.')


@pytest.mark.parametrize('labels,method,missing', [
    (['1', '1', '1'], 0, 0),
    (['0 2', '1 0', '0 2'], 1, 1),
])
def test_model_rejects_empty_groups(tmp_path, gpumd_command, labels, method, missing):
    rows = [f'Cu {5 + 2 * i} 5 5 {label}' for i, label in enumerate(labels)]
    _write_grouped_atoms(tmp_path / 'model.xyz', rows, len(labels[0].split()))
    result = _execute(tmp_path, gpumd_command, POTENTIAL + NVE + 'run 1\n',
                      {'potential.txt': CU_INPUTS['potential.txt']})
    _assert_error(result, f'Group {missing} of grouping method {method} is empty.')


def test_dump_cg_requires_nonempty_beads(tmp_path, gpumd_command):
    _write_grouped_atoms(tmp_path / 'model.xyz', [
        'Cu 5 5 5 0', 'Cu 7.5 5 5 2', 'Cu 10 5 5 2',
    ], 1)
    (tmp_path / 'bead_name.txt').write_text('Cu\nCu\nCu\n')
    run = POTENTIAL + 'velocity 300 seed 20260916\n' + NVE + 'dump_cg 1 0\nrun 1\n'
    result = _execute(tmp_path, gpumd_command, run, {'potential.txt': CU_INPUTS['potential.txt']})
    _assert_error(result, 'Group 1 of grouping method 0 is empty.')
    assert not (tmp_path / 'train.xyz').exists()


@pytest.mark.parametrize('x2,tolerance,steps,expected_x', [
    (5, -1, 1, [2, 5]),
    (5, 0, 1, [2, 5]),
    (2.2, 1e-8, 1, [2, 2.2]),
    (2.2, 1e-8, 2, [2.02, 2.18]),
])
def test_sd_zero_force_and_rejected_trial(tmp_path, gpumd_command, x2, tolerance, steps, expected_x):
    _write_grouped_atoms(tmp_path / 'model.xyz', ['Ar 2 2 2 0', f'Ar {x2} 2 2 0'], 1)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 0.14 2\n')
    run = POTENTIAL + f'minimize sd {tolerance} {steps}\ntime_step 0\n' + NVE
    run += 'dump_xyz 1 relaxed.xyz precision double\nrun 1\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    positions = np.loadtxt(tmp_path / 'relaxed.xyz', skiprows=2, usecols=(1, 2, 3))
    np.testing.assert_allclose(positions, [[x, 2, 2] for x in expected_x], rtol=0, atol=1e-12)


def test_sd_rejects_nonfinite_initial_state(tmp_path, gpumd_command):
    _write_grouped_atoms(tmp_path / 'model.xyz', ['Ar 2 2 2 0'] * 2, 1)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    result = _execute(tmp_path, gpumd_command, POTENTIAL + 'minimize sd 1e-5 1\n', {})
    _assert_error(result, 'SD minimization encountered a non-finite value.')


def test_fixed_cell_fire_last_update(tmp_path, gpumd_command):
    _write_grouped_atoms(tmp_path / 'model.xyz', ['Ar 2 2 2 0', 'Ar 3 2 2 0'], 1)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    result = _execute(tmp_path, gpumd_command, POTENTIAL + 'minimize fire 20 1\n', {})
    _assert_success(result)
    steps = [line.split() for line in result.stdout.splitlines() if 'step 1: total_potential =' in line]
    assert len(steps) == 1, result.stdout
    assert float(steps[0][4]) == pytest.approx(-0.35407347, abs=2e-6)
    assert float(steps[0][8]) == pytest.approx(17.09851, abs=5e-5)


def test_fixed_cell_fire_rejects_nonfinite_last_update(tmp_path, gpumd_command):
    _write_grouped_atoms(tmp_path / 'model.xyz', ['Ar 2 2 2 0', 'Ar 3.25 2 2 0'], 1)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n721 1 2\n')
    result = _execute(tmp_path, gpumd_command, POTENTIAL + 'minimize fire 1e-5 1\n', {})
    _assert_error(result, 'FIRE minimization encountered a non-finite value.')
    assert 'step 0: total_potential =' in result.stdout, result.stdout


def _run_variable_cell_fire(tmp_path, gpumd_command, epsilon, hydrostatic, x2=3.12245):
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="16 0 0 0 16 0 0 0 16" pbc="T T T" Properties=species:S:1:pos:R:3\n'
        f'Ar 2 2 2\nAr {x2} 2 2\n')
    (tmp_path / 'potential.txt').write_text(f'lj 1 Ar\n{epsilon} 1 2\n')
    run = POTENTIAL + f'minimize fire 0.02 1 1 {hydrostatic}\ntime_step 0\n' + NVE
    run += 'dump_xyz 1 relaxed.xyz precision double\nrun 1\n'
    return _execute(tmp_path, gpumd_command, run, {})


@pytest.mark.parametrize('epsilon,hydrostatic,distance,converged', [
    (18, 1, 1.122459, True),
    (18, 0, 1.122459, False),
    (24, 0, 1.122462, True),
])
def test_variable_cell_fire_last_update(tmp_path, gpumd_command, epsilon, hydrostatic, distance,
                                        converged):
    result = _run_variable_cell_fire(tmp_path, gpumd_command, epsilon, hydrostatic)
    _assert_success(result)
    assert 'step 1: total_potential =' in result.stdout, result.stdout
    assert ('Converged!' in result.stdout) == converged, result.stdout
    x = np.loadtxt(tmp_path / 'relaxed.xyz', skiprows=2, usecols=1)
    assert x[1] - x[0] == pytest.approx(distance, abs=1e-6)


@pytest.mark.parametrize('hydrostatic', [0, 1])
def test_variable_cell_fire_rejects_nonfinite(tmp_path, gpumd_command, hydrostatic):
    result = _run_variable_cell_fire(tmp_path, gpumd_command, 18, hydrostatic, x2=2)
    _assert_error(result, 'Variable-cell FIRE encountered a non-finite value.')


def test_deposition_initializes_only_the_first_subrun(tmp_path, gpumd_command):
    fixtures = REPO_ROOT / 'tests/regression/gpumd/fixtures'
    inputs = {
        'model.xyz': fixtures / 'systems/deposition_lj_no_velocity.xyz',
        'potential.txt': fixtures / 'potentials/neighbor_alias_lj.txt',
        'add_atoms.txt': fixtures / 'deposition/add_atoms_ar.txt',
    }
    run_input = (
        'deposit 1 -1 0 file add_atoms.txt\n'
        'potential potential.txt\n'
        'velocity 300 seed 20260918\n'
        'change_box 1\n'
        'minimize sd 1e-6 1\n'
        'velocity_ramp vx 0 0 x 0 12\n'
        'time_step 1e-20\n'
        'ensemble nve\n'
        'run 1\n'
    )
    result = _execute(tmp_path, gpumd_command, run_input, inputs)
    _assert_success(result)
    assert result.stdout.count('Energy minimization started.') == 1
    assert result.stdout.count('Change box:') == 1
    assert result.stdout.count('Add a linear velocity ramp once.') == 1
    assert result.stdout.count('Initialized velocities with input T') == 1
    assert (tmp_path / 'run.in.original').read_text() == run_input
    final = (tmp_path / 'run.in').read_text().splitlines()
    assert [line.split()[0] for line in final if line.strip()] == [
        'potential', 'time_step', 'ensemble', 'dump_xyz', 'run',
    ]
    for index in (0, 1):
        lines = (tmp_path / f'deposited_{index}.xyz').read_text().splitlines()
        assert int(lines[0]) == 2 + index
        assert 'vel:R:3' in lines[1]


def _write_moving_atoms(tmp_path, positions, masses, velocities, groups):
    rows = ['Ar ' + ' '.join(map(str, (*r, m, *v, *g)))
            for r, m, v, g in zip(positions, masses, velocities, groups)]
    (tmp_path / 'model.xyz').write_text(
        f'{len(rows)}\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        f'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:{len(groups[0])}\n'
        + '\n'.join(rows) + '\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')


@pytest.mark.parametrize('fix,dof', [('', 12), ('fix 0\n', 6)])
def test_nphug_temperature_correction(tmp_path, gpumd_command, fix, dof):
    positions = [[x, 2, 2] for x in (2, 6, 10, 14)]
    velocity = [[.002, 0, 0], [-.002, 0, 0]] * 2
    _write_moving_atoms(tmp_path, positions, [40] * 4, velocity, [[0], [0], [1], [1]])
    corrections = []
    for e0 in (.06, .12):
        run = POTENTIAL + fix + f'time_step .1\nensemble nphug iso 0 0 e0 {e0}\nrun 1\n'
        result = _execute(tmp_path, gpumd_command, run, {})
        _assert_success(result)
        corrections.append(float(result.stdout.split('dHugoniot:')[1].split()[0]))
    expected = .06 / (dof * 8.617333262e-5)
    np.testing.assert_allclose(corrections[1] - corrections[0], expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize('axes,end,velocity,stretch', [
    ('yz', [8, 2, 2], [[.005, 0, 0], [.005, 0, 0]], False),
    ('xz', [6, 2, 2], [[0, .005, 0], [0, -.005, 0]], False),
    ('xz', [2, 6, 2], [[0, .005, 0], [0, -.005, 0]], True),
])
def test_fixed_axis_velocity_correction_rescaling(tmp_path, gpumd_command, axes, end, velocity, stretch):
    _write_moving_atoms(tmp_path, [[2, 2, 2], end], [40, 40], velocity, [[0], [0]])
    run = POTENTIAL + f'fix 0 {axes}\ncorrect_velocity 10\ntime_step 1\n' + NVT
    run += 'dump_thermo 1\ndump_xyz 1 state.xyz precision double velocity\nrun 2\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    lines = (tmp_path / 'state.xyz').read_text().splitlines()
    thermo = np.loadtxt(tmp_path / 'thermo.out', usecols=(0, 1))
    assert len(lines) == 8 and thermo.shape == (2, 2)
    kb = 8.617343e-5
    temperature = 40 * (.005 * 10.18051) ** 2 / kb if stretch else 0
    for i in range(2):
        state = np.loadtxt(lines[4 * i + 2:4 * i + 4], usecols=(4, 5, 6))
        if stretch:
            np.testing.assert_allclose(thermo[i], [temperature, kb * temperature], rtol=1e-9)
            temperature += (300 - temperature) / 100
            speed = np.sqrt(kb * temperature / 40) / 10.18051
            np.testing.assert_allclose(state, [[0, speed, 0], [0, -speed, 0]], rtol=1e-12)
        else:
            np.testing.assert_array_equal(thermo[i], 0)
            np.testing.assert_array_equal(state, 0)


@pytest.mark.parametrize('axes,pos,mass,vy,expected', [
    ('xz', [[1.4, 2, 2], [1.4, 6, 2]], [12, 12], [.005, -.005], [.005, -.005]),
    ('xz', [[2, 2, 2], [6, 2, 2], [10, 2, 2]], [40] * 3, [-.005, 0, .005], [0] * 3),
    ('xz', [[8, 2, 2], [4, 2, 2], [28, 2, 2]], [40, 50, 10], [0, -.007, .035], [0] * 3),
    ('x', [[2, 2, 2], [6, 2, 2], [2, 6, 2], [2, 2, 6]], [40] * 4, [0, .005, 0, 0], [0] * 4),
    ('xz', [[2, 2, 2], [6, 2, 2], [10, 2, 2]], [40] * 3,
     [-.005 + 1e-12, -2e-12, .005 + 1e-12], [1e-12, -2e-12, 1e-12]),
])
def test_fixed_axis_velocity_correction_roundoff(tmp_path, gpumd_command, axes, pos, mass, vy, expected):
    n = len(mass)
    rigid = not any(expected)
    _write_moving_atoms(tmp_path, pos, mass, [[0, v, 0] for v in vy], [[0]] * n)
    run = POTENTIAL + f'fix 0 {axes}\ncorrect_velocity 10\ntime_step 1\n' + (NVT if rigid else NVE)
    run += 'dump_thermo 1\ndump_xyz 1 state.xyz precision double velocity\nrun 2\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    lines = (tmp_path / 'state.xyz').read_text().splitlines()
    assert len(lines) == 2 * (n + 2)
    for i in (0, n + 2):
        state = np.loadtxt(lines[i + 2:i + 2 + n], usecols=(4, 5, 6))
        np.testing.assert_array_equal(state[:, [0, 2]], 0)
        np.testing.assert_allclose(state[:, 1], expected, rtol=0, atol=0 if rigid else 2e-17)
    if rigid:
        np.testing.assert_array_equal(np.loadtxt(tmp_path / 'thermo.out', usecols=(0, 1)), 0)


@pytest.mark.parametrize('fix', ['', 'fix 0 x\n'])
def test_fixed_axis_velocity_correction_collinear_group(tmp_path, gpumd_command, fix):
    positions = [[2, 2, 2], [6, 2, 2], [10, 2, 2]]
    velocity = [[.002, .001, 0], [-.002, -.001, 0], [0, 0, 0]]
    _write_moving_atoms(tmp_path, positions, [40] * 3, velocity, [[1], [1], [0]])
    run = POTENTIAL + fix + 'correct_velocity 10 0\ntime_step 1\n' + NVE
    run += 'dump_xyz 1 state.xyz precision double velocity\nrun 11\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    lines = (tmp_path / 'state.xyz').read_text().splitlines()
    assert len(lines) == 11 * 5
    expected = [[.002, 0, 0], [-.002, 0, 0], [0, 0, 0]]
    for step in (0, 10):
        actual = np.loadtxt(lines[5 * step + 2:5 * step + 5], usecols=(4, 5, 6))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize('axes', ['x', 'yz'])
def test_fixed_axis_velocity_correction(tmp_path, gpumd_command, axes):
    positions = 2 + 4 * np.indices((2, 2, 2)).reshape(3, -1).T
    mass = np.arange(32, 40)
    velocity = np.random.default_rng(42).normal(0, .003, positions.shape)
    fixed = np.arange(8) % 2 if axes == 'x' else np.zeros(8, dtype=int)
    groups = np.column_stack((np.arange(8) // 4, fixed))
    _write_moving_atoms(tmp_path, positions, mass, velocity, groups)
    run = POTENTIAL + f'fix 1 0 {axes}\ncorrect_velocity 10 0\ntime_step 1\n' + NVE
    run += 'dump_xyz 1 state.xyz precision double velocity\nrun 1\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    actual = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=(4, 5, 6))
    free = np.ones_like(velocity, dtype=bool)
    for axis in axes:
        free[fixed == 0, 'xyz'.index(axis)] = False
    expected = np.zeros_like(velocity)
    for label in (0, 1):
        i, d = np.nonzero(free & (groups[:, :1] == label))
        unit = np.eye(3)[d]
        weight = np.sqrt(mass[i])
        modes = np.column_stack((unit, np.cross(positions[i], unit))) * weight[:, None]
        w = velocity[i, d] * weight
        expected[i, d] = (w - modes @ np.linalg.lstsq(modes, w, rcond=None)[0]) / weight
    assert np.linalg.norm(expected) > 1e-4
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def _heat_step(tmp_path, gpumd_command, ensemble, velocity, groups, error=None):
    n = len(velocity)
    positions = np.full((n, 3), 2)
    positions[:, 0] += 3 * np.arange(n)
    _write_moving_atoms(tmp_path, positions, [40] * n, velocity, groups)
    run = POTENTIAL + f'time_step 1\nfix 1 0 yz\nensemble {ensemble} 0 1\n'
    run += 'compute 0 1 1 temperature\ndump_xyz 1 state.xyz precision double velocity\nrun 1\n'
    result = _execute(tmp_path, gpumd_command, run, {})
    if error:
        _assert_error(result, error)
        return
    _assert_success(result)
    final = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=(4, 5, 6))
    np.testing.assert_array_equal(final[groups[:, 1] == 0, 1:], 0)
    return final, np.loadtxt(tmp_path / 'compute.out')[-2:]


@pytest.mark.parametrize('ensemble', ['heat_bdp', 'heat_nhc', 'heat_lan'])
def test_fixed_axis_heat_baths(tmp_path, gpumd_command, ensemble):
    labels = np.array([0] * 5 + [1, 1])
    groups = np.column_stack((labels, labels))
    velocity = np.tile([.00299, .003, -.002], (7, 1))
    velocity[-1, 0] *= -1
    if ensemble == 'heat_lan':
        groups[[3, 5], 1] = [1, 0]
    velocity[4, 0] += 1e-12 if ensemble == 'heat_bdp' else .001
    final, heat = _heat_step(tmp_path, gpumd_command, f'{ensemble} 300 100 10', velocity, groups)
    velocity[groups[:, 1] == 0, 1:] = 0
    if ensemble != 'heat_lan':
        np.testing.assert_allclose(final[:5].mean(axis=0), velocity[:5].mean(axis=0),
                                   rtol=0, atol=1e-14)
    change = 20 * 10.18051 ** 2 * np.sum(velocity ** 2 - final ** 2, axis=1)
    np.testing.assert_allclose(heat, np.bincount(labels, change), rtol=1e-6, atol=1e-13)


@pytest.mark.parametrize('ensemble', ['heat_nhc 300 10 20', 'heat_hybrid nhc nhc 300 10 10 20'])
def test_fixed_axis_heat_nhc_target(tmp_path, gpumd_command, ensemble):
    groups = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    velocity = np.zeros((4, 3))
    speeds = np.sqrt(np.array([320, 3 * 280]) * 8.617343e-5 / (2 * 40)) / 10.18051
    velocity[:, 0] = .002 + np.repeat(speeds, 2) * [1, -1, 1, -1]
    final, heat = _heat_step(tmp_path, gpumd_command, ensemble, velocity, groups)
    np.testing.assert_allclose(final, velocity, rtol=0, atol=1e-14)
    np.testing.assert_allclose(heat, 0, rtol=0, atol=1e-13)


def test_fixed_axis_heat_bdp_rejects_pure_drift(tmp_path, gpumd_command):
    velocity = np.tile([.00299, .003, -.002], (7, 1))
    velocity[-1, 0] *= -1
    groups = np.array([[0, 0]] * 5 + [[1, 1]] * 2)
    _heat_step(tmp_path, gpumd_command, 'heat_bdp 300 100 10', velocity, groups,
               'requires positive finite kinetic energy')


@pytest.mark.parametrize('hot, cold, exchange', [
    (.2, .2, .1), (0, .2, 0), (.2, 0, 0), (.2, .04, .0396),
])
def test_fixed_axis_heat_power_balance(tmp_path, gpumd_command, hot, cold, exchange):
    groups = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    velocity = np.zeros((4, 3))
    speeds = np.sqrt(np.array([hot, cold]) / 40) / 10.18051
    velocity[:, 0] = .002 + np.repeat(speeds, 2) * [1, -1, 1, -1]
    final, heat = _heat_step(tmp_path, gpumd_command, 'heat_nhc_power 300 100 .1', velocity, groups)
    relative = (final[::2] - final[1::2]) * .5
    energy = 40 * 10.18051 ** 2 * np.sum(relative ** 2, axis=1)
    np.testing.assert_allclose(energy, [hot + exchange, cold - exchange], rtol=0, atol=1e-13)
    np.testing.assert_allclose(heat, [-exchange, exchange], rtol=0, atol=1e-13)


@pytest.mark.parametrize('vx,mx,my,dt', [
    (.001, .012, .016, .05), (.04, .012, .016, .025), (.001, 0, 0, 1),
])
def test_adaptive_time_step_with_move(tmp_path, gpumd_command, vx, mx, my, dt):
    _write_moving_atoms(tmp_path, [[2, 2, 2], [8, 2, 2]], [40, 40],
                        [[vx, .2, .3], [.2, .3, .4]], [[0], [1]])
    run = POTENTIAL + f'time_step 1 .001\nfix 0 yz\nmove 1 {mx} {my} 0\n'
    run += 'ensemble nvt_ber 300 300 1000000\ndump_thermo 1\n'
    run += 'dump_xyz 1 state.xyz precision double velocity\nrun 3\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    lines = (tmp_path / 'state.xyz').read_text().splitlines()
    assert len(lines) == 12
    for i in range(3):
        time = (i + 1) * dt
        assert float(lines[4 * i + 1].split()[0].split('=')[1]) == pytest.approx(time)
        state = np.loadtxt(lines[4 * i + 2:4 * i + 4], usecols=range(1, 7))
        np.testing.assert_allclose(state, [
            [2 + vx * time, 2, 2, vx, 0, 0], [8 + mx * time, 2 + my * time, 2, 0, 0, 0],
        ], rtol=0, atol=1e-12)
    kinetic = 20 * (10.18051 * vx) ** 2
    thermo = np.loadtxt(tmp_path / 'thermo.out', usecols=(0, 1))
    np.testing.assert_allclose(thermo, [[2 * kinetic / 8.617343e-5, kinetic]] * 3, rtol=1e-9)


def test_single_free_component_with_move(tmp_path, gpumd_command):
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1\n'
        'Ar 2 2 2 40 .2 .3 .004 0\nAr 8 2 2 40 .2 .3 .4 1\n')
    run = POTENTIAL + 'time_step 1\nfix 0 xy\nmove 1 .001 0 0\n'
    run += 'ensemble nvt_bdp 300 300 100\ndump_thermo 1\n'
    run += 'dump_xyz 1 state.xyz precision double velocity\nrun 1\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    kinetic = 20 * (10.18051 * .004) ** 2
    thermo = np.loadtxt(tmp_path / 'thermo.out')
    np.testing.assert_allclose(thermo[:2], [2 * kinetic / 8.617343e-5, kinetic], rtol=1e-9)
    state = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=range(1, 7))
    assert np.isfinite(state).all()
    np.testing.assert_allclose(state[0, :5], [2, 2, 2.004, 0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(state[1], [8.001, 2, 2, 0, 0, 0], rtol=0, atol=1e-12)


def test_fixed_axis_dynamics_and_release(tmp_path, gpumd_command):
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1\n'
        'Ar 2 2 2 40 .2 .003 .004 0\nAr 3 2 2 40 -.2 .003 .004 0\n')
    run = POTENTIAL + 'time_step 1\nfix 0\n' + NVE + 'fix 0 x\n'
    run += 'dump_xyz 1 fixed.xyz precision double velocity force\ndump_thermo 1\nrun 1\n'
    run += NVE + 'dump_xyz 1 free.xyz precision double velocity\nrun 1\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    step = np.loadtxt(tmp_path / 'fixed.xyz', skiprows=2, usecols=range(1, 8))
    np.testing.assert_allclose(step[:, :6], [
        [2, 2.003, 2.004, 0, .003, .004], [3, 2.003, 2.004, 0, .003, .004],
    ], rtol=0, atol=1e-12)
    np.testing.assert_allclose(step[:, 6], [-24, 24], rtol=1e-6)
    kinetic = 40 * 10.18051 ** 2 * (.003 ** 2 + .004 ** 2)
    thermo = np.loadtxt(tmp_path / 'thermo.out')
    np.testing.assert_allclose(thermo[:2], [2 * kinetic / (4 * 8.617343e-5), kinetic], rtol=1e-9)
    x = np.loadtxt(tmp_path / 'free.xyz', skiprows=2, usecols=1)
    assert x[0] < 2 and x[1] > 3


@pytest.mark.parametrize('commands,message', [
    ('fix 0 yx\n', 'Fixed directions must be'),
    ('fix 0\nmove 1 .001 0 0\n' + NVT, 'requires at least one free degree of freedom'),
    ('fix 1 0 z\nensemble heat_nhc 300 100 10 0 1\n', 'must have the same fixed directions'),
])
def test_invalid_fixed_directions(tmp_path, gpumd_command, commands, message):
    _write_grouped_atoms(tmp_path / 'model.xyz', [
        'Ar 2 2 2 0 0', 'Ar 5 2 2 0 1', 'Ar 8 2 2 1 0', 'Ar 11 2 2 1 1',
    ], 2)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    result = _execute(tmp_path, gpumd_command, POTENTIAL + commands + 'run 1\n', {})
    _assert_error(result, message)


def _minimize_fixed_atoms(tmp_path, gpumd_command, rows, commands, grouping_count=1):
    _write_grouped_atoms(tmp_path / 'model.xyz', rows, grouping_count)
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    run = POTENTIAL + commands + 'time_step 0\n' + NVE
    run += 'dump_xyz 1 relaxed.xyz precision double\nrun 1\n'
    _assert_success(_execute(tmp_path, gpumd_command, run, {}))
    return np.loadtxt(tmp_path / 'relaxed.xyz', skiprows=2, usecols=(1, 2, 3))


@pytest.mark.parametrize('minimizer,expected_y', [
    ('sd 1e-6 1', [1.9, 2.7]),
    ('fire 16 1', [2.0, 2.6]),
])
def test_fixed_axis_minimization(tmp_path, gpumd_command, minimizer, expected_y):
    rows = ['Ar 2 2 2 0 0', 'Ar 2.8 2.6 2 1 0']
    commands = f'fix 1 0 x\nminimize {minimizer}\n'
    positions = _minimize_fixed_atoms(tmp_path, gpumd_command, rows, commands, 2)
    np.testing.assert_allclose(positions[:, 0], [2, 2.8], rtol=0, atol=1e-12)
    np.testing.assert_allclose(positions[:, 1], expected_y, rtol=0, atol=1e-12)


@pytest.mark.parametrize('hydrostatic', [0, 1])
def test_fixed_axis_variable_cell_fire(tmp_path, gpumd_command, hydrostatic):
    rows = ['Ar 2 2 2 0', 'Ar 2.8 2.6 2 0']
    commands = f'fix 0 x\nminimize fire 1e-6 1 1 {hydrostatic}\n'
    positions = _minimize_fixed_atoms(tmp_path, gpumd_command, rows, commands)
    header = (tmp_path / 'relaxed.xyz').read_text().splitlines()[1]
    cell = np.fromstring(header.split('Lattice="')[1].split('"')[0], sep=' ').reshape(3, 3)
    initial = np.array([[2, 2, 2], [2.8, 2.6, 2]])
    affine = initial @ cell / 30
    assert affine[0, 0] > initial[0, 0]
    np.testing.assert_allclose(positions[:, 0], affine[:, 0], rtol=0, atol=1e-10)
    assert positions[0, 1] < affine[0, 1] and positions[1, 1] > affine[1, 1]


def test_fire_excludes_fixed_force_from_mixing(tmp_path, gpumd_command):
    results = []
    for x in (11, 11.5):
        workdir = tmp_path / str(x)
        workdir.mkdir()
        rows = ['Ar 2 2 2 0', 'Ar 2 3 2 0', 'Ar 10 2 2 0', f'Ar {x} 2 2 0']
        commands = 'fix 0 x\nminimize fire 1e-6 3\n'
        positions = _minimize_fixed_atoms(workdir, gpumd_command, rows, commands)
        np.testing.assert_allclose(positions[2:, 0], [10, x], rtol=0, atol=1e-12)
        assert positions[0, 1] < 2
        results.append(positions[:2])
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize('hydrostatic', [0, 1])
def test_fixed_group_variable_cell_fire(tmp_path, gpumd_command, hydrostatic):
    rows = ['Ar 2 2 2 0', 'Ar 3 2 2 0', 'Ar 10 10 10 1']
    commands = f'fix 0\nminimize fire 1e-6 1 1 {hydrostatic}\n'
    positions = _minimize_fixed_atoms(tmp_path, gpumd_command, rows, commands)
    header = (tmp_path / 'relaxed.xyz').read_text().splitlines()[1]
    length = float(header.split('Lattice="')[1].split()[0])
    assert length > 30
    np.testing.assert_allclose(positions[:2, 0], np.array([2, 3]) * length / 30,
                               rtol=0, atol=1e-10)
