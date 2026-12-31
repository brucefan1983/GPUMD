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
    # At x2=5 the atoms are outside the cutoff. At x2=2.2 the first trial moves
    # both atoms to 2.1, so SD must restore the pair or retry with a smaller step.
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
    # At epsilon=18, one update puts the pressure below 1e-4 GPa while xx stress stays above it.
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
