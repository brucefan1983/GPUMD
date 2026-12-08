import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read
from calorine.calculators import GPUNEP
from calorine.gpumd import write_xyz

from conftest import MODELS_DIR, REPO_ROOT, TOLERANCES
from nep_model_helpers import write_scaled_nep_model

pytestmark = pytest.mark.fast
CARBON = MODELS_DIR / 'nep_C.txt'
REGRESSION_FIXTURES = REPO_ROOT / 'tests_regression' / 'gpumd' / 'fixtures'
TEMPERATURE_MODEL = REGRESSION_FIXTURES / 'potentials' / 'temperature_F_nep.txt'
TEMPERATURE_STRUCTURE = REGRESSION_FIXTURES / 'systems' / 'temperature_F_512.xyz'
PBTE_MODEL = REGRESSION_FIXTURES / 'models' / 'observer_PbTe.txt'
PBTE_STRUCTURE = REGRESSION_FIXTURES / 'systems' / 'observer_pbte_250.xyz'


def diamond(repeat=2):
    atoms = bulk('C', 'diamond', a=3.567, cubic=True).repeat(repeat)
    atoms.rattle(0.05, seed=1)
    return atoms


def run_gpumd(directory, executable, structure, models, commands, success=True):
    directory.mkdir()
    if isinstance(structure, Path):
        shutil.copyfile(structure, directory / 'model.xyz')
    else:
        write_xyz(str(directory / 'model.xyz'), structure)
    lines = [f'potential {model}' for model in models] + commands
    (directory / 'run.in').write_text('\n'.join(lines) + '\n')
    result = subprocess.run(
        [str(executable)], cwd=directory, capture_output=True, text=True, timeout=300
    )
    log = result.stdout + result.stderr
    if success:
        assert result.returncode == 0, log
    else:
        assert result.returncode != 0, log
    return log


def thermo(directory, name='thermo.out'):
    return np.atleast_2d(np.loadtxt(directory / name))


def combined_commands(mode, ensemble='nve', step_size=0.25, steps=3, extra=()):
    return [
        'velocity 300 seed 7',
        f'ensemble {ensemble}',
        f'time_step {step_size}',
        f'dump_observer {mode} 1 1 1 1',
        *extra,
        'dump_thermo 1',
        f'run {steps}',
    ]


def single_point(frame, model, executable, directory):
    atoms = frame.copy()
    atoms.set_momenta(None)
    atoms.arrays.pop('vel', None)
    atoms.calc = GPUNEP(str(model), command=executable, directory=str(directory))
    return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(voigt=False)


@pytest.mark.parametrize('mode', ['average', 'sum'])
@pytest.mark.parametrize('case', ['single', 'identical', 'different', 'three'])
@pytest.mark.parametrize('repeat', [2, 6], ids=['small_box', 'large_box'])
def test_combination_matches_independent_neps(tmp_path, gpumd_command, mode, case, repeat):
    scaled = write_scaled_nep_model(CARBON, tmp_path / 'scaled.nep')
    models = {
        'single': [CARBON],
        'identical': [CARBON, CARBON],
        'different': [CARBON, scaled],
        'three': [CARBON, scaled, CARBON],
    }[case]
    directory = tmp_path / 'combined'
    run_gpumd(directory, gpumd_command, diamond(repeat), models, combined_commands(mode))
    np.testing.assert_array_equal(thermo(directory, 'observer.out'), thermo(directory))
    assert not (directory / 'observer0.xyz').exists()
    frame = read(directory / 'observer.xyz', index=-1)
    references = {
        model: single_point(frame, model, gpumd_command, tmp_path / f'reference_{i}')
        for i, model in enumerate(dict.fromkeys(models))
    }
    factor = 1.0 / len(models) if mode == 'average' else 1.0
    energy = factor * sum(references[model][0] for model in models)
    forces = factor * sum(references[model][1] for model in models)
    stress = factor * sum(references[model][2] for model in models)
    np.testing.assert_allclose(frame.get_potential_energy(), energy, **TOLERANCES['energy'])
    np.testing.assert_allclose(
        frame.get_forces(), forces, rtol=0.0, atol=2e-4 * factor * len(models)
    )
    np.testing.assert_allclose(
        -frame.info['virial'] / frame.get_volume(), stress,
        rtol=TOLERANCES['virial']['rtol'], atol=TOLERANCES['virial']['atol'] * len(models)
    )


def test_single_sum_leaves_trajectory_unchanged(tmp_path, gpumd_command):
    common = ['velocity 300 seed 7', 'ensemble nve', 'time_step 0.25']
    for name, observer in [('control', []), ('sum', ['dump_observer sum 1 1 1 1'])]:
        run_gpumd(
            tmp_path / name, gpumd_command, diamond(), [CARBON],
            common + observer + ['dump_thermo 1', 'dump_restart 1', 'run 5']
        )
    np.testing.assert_allclose(thermo(tmp_path / 'sum'), thermo(tmp_path / 'control'),
                               rtol=1e-7, atol=1e-7)
    a = read(tmp_path / 'control' / 'restart.xyz')
    b = read(tmp_path / 'sum' / 'restart.xyz')
    np.testing.assert_allclose(a.positions, b.positions, rtol=0, atol=1e-8)


def test_combination_mode_is_reset_at_run_boundary(tmp_path, gpumd_command):
    scaled = write_scaled_nep_model(CARBON, tmp_path / 'scaled.nep')
    commands = ['velocity 300 seed 7', 'time_step 1e-8']
    for mode in ('sum', None, 'average', None, 'observe'):
        commands += ['ensemble nve']
        if mode is not None:
            commands += [f'dump_observer {mode} 1 1 0 0']
        commands += ['dump_thermo 1', 'run 1']
    directory = tmp_path / 'runs'
    run_gpumd(directory, gpumd_command, diamond(), [CARBON, scaled], commands)
    energies = thermo(directory)[:, 2]
    assert len(energies) == 5
    np.testing.assert_allclose(energies[0], 2 * energies[2], **TOLERANCES['energy'])
    np.testing.assert_allclose(energies[[1, 3, 4]], energies[1], **TOLERANCES['energy'])
    assert not np.isclose(energies[2], energies[1], **TOLERANCES['energy'])
    np.testing.assert_array_equal(thermo(directory, 'observer.out'), thermo(directory)[[0, 2]])
    np.testing.assert_allclose(thermo(directory, 'observer0.out')[-1, 2], energies[1],
                               **TOLERANCES['energy'])


def test_sum_with_active_preserves_dynamics(tmp_path, gpumd_command):
    scaled = write_scaled_nep_model(CARBON, tmp_path / 'scaled.nep')
    for name, extra in [('control', ()), ('active', ('active 1 1 1 1 0.0',))]:
        run_gpumd(tmp_path / name, gpumd_command, diamond(), [CARBON, scaled],
                  combined_commands('sum', extra=extra))
    np.testing.assert_allclose(thermo(tmp_path / 'active'), thermo(tmp_path / 'control'),
                               rtol=1e-7, atol=1e-7)
    frame = read(tmp_path / 'active' / 'active.xyz', index=-1)
    energy, forces, _ = single_point(frame, CARBON, gpumd_command, tmp_path / 'reference')
    np.testing.assert_allclose(frame.get_potential_energy(), energy, **TOLERANCES['energy'])
    np.testing.assert_allclose(frame.get_forces(), forces, rtol=0, atol=2e-4)


def test_pimd_sum_output_matches_thermo(tmp_path, gpumd_command):
    directory = tmp_path / 'pimd'
    run_gpumd(directory, gpumd_command, diamond(), [CARBON, CARBON],
              combined_commands('sum', ensemble='pimd 4 300 400 100', step_size=0.5, steps=10))
    np.testing.assert_array_equal(thermo(directory, 'observer.out'), thermo(directory))


def ordinary_fluorine_model(directory):
    path = directory / 'ordinary_F.nep'
    text = CARBON.read_text()
    assert text.startswith('nep 1 C\n')
    path.write_text(text.replace('nep 1 C\n', 'nep 1 F\n', 1))
    return path


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('temperature', [300, 600])
def test_mixed_temperature_nep_dispatch(tmp_path, gpumd_command, reverse, temperature):
    models = [ordinary_fluorine_model(tmp_path), TEMPERATURE_MODEL]
    if reverse:
        models.reverse()
    for mode in ('observe', 'average'):
        run_gpumd(tmp_path / mode, gpumd_command, TEMPERATURE_STRUCTURE, models,
                  combined_commands(mode, ensemble=f'nvt_ber {temperature} {temperature} 100',
                                    step_size=1e-8, steps=1))
    independent = [read(tmp_path / 'observe' / f'observer{i}.xyz') for i in range(2)]
    averaged = read(tmp_path / 'average' / 'observer.xyz')
    np.testing.assert_allclose(
        averaged.get_potential_energy(), np.mean([a.get_potential_energy() for a in independent]),
        **TOLERANCES['energy'])
    np.testing.assert_allclose(
        averaged.get_forces(), np.mean([a.get_forces() for a in independent], axis=0),
        rtol=0, atol=2e-4)
    np.testing.assert_allclose(
        -averaged.info['virial'] / averaged.get_volume(),
        np.mean([-a.info['virial'] / a.get_volume() for a in independent], axis=0),
        **TOLERANCES['virial'])


@pytest.mark.parametrize('reverse', [False, True])
def test_sum_rejects_temperature_dependent_models(tmp_path, gpumd_command, reverse):
    models = [ordinary_fluorine_model(tmp_path), TEMPERATURE_MODEL]
    if reverse:
        models.reverse()
    log = run_gpumd(tmp_path / 'invalid', gpumd_command, TEMPERATURE_STRUCTURE, models,
                    combined_commands('sum'), success=False)
    assert 'dump_observer sum requires short-range energy NEP models without dftd3.' in log


def test_sum_rejects_dftd3(tmp_path, gpumd_command):
    commands = ['dftd3 pbe 3.9 3'] + combined_commands('sum')
    log = run_gpumd(tmp_path / 'invalid', gpumd_command, diamond(), [CARBON, CARBON],
                    commands, success=False)
    assert 'dump_observer sum requires short-range energy NEP models without dftd3.' in log


@pytest.mark.parametrize('mc_first', [False, True])
@pytest.mark.parametrize('mc', [
    'mc canonical 1 1 300 300',
    'mc sgc 1 1 300 300 2 Te 0 Pb 0',
    'mc vcsgc 1 1 300 300 2 Te 0 Pb 0 100',
])
def test_mc_rejects_multiple_potential_sum(tmp_path, gpumd_command, mc_first, mc):
    actions = ['dump_observer sum 1 1 0 0', mc]
    if mc_first:
        actions.reverse()
    log = run_gpumd(tmp_path / 'invalid', gpumd_command, PBTE_STRUCTURE, [PBTE_MODEL, PBTE_MODEL],
                    ['velocity 300 seed 7', 'ensemble nve', *actions, 'run 1'], success=False)
    assert 'mc is incompatible with dump_observer sum with multiple potentials.' in log


@pytest.mark.parametrize('mode', ['average', 'sum'])
def test_ti_nep_rejects_combined_potentials(tmp_path, gpumd_command, mode):
    log = run_gpumd(tmp_path / 'invalid', gpumd_command, diamond(), [CARBON, CARBON],
                    combined_commands(mode, ensemble='ti_nep temp 300 tequil 0 tswitch 1', steps=2),
                    success=False)
    assert 'ensemble ti_nep is incompatible with dump_observer average or sum.' in log


def test_partitioned_nep_combination(tmp_path):
    executable = os.environ.get('GPUMD_P8_PARTITIONED')
    if not executable:
        pytest.skip('Set GPUMD_P8_PARTITIONED to a P8 executable built with -DZHEYONG.')
    executable = Path(executable).resolve()
    assert executable.is_file(), executable
    model = REPO_ROOT / 'potentials' / 'nep' / 'nep89_20250409' / 'nep89_20250409.txt'
    atoms = bulk('Cu', 'fcc', a=3.615, cubic=True).repeat((16, 12, 12))
    atoms.rattle(0.02, seed=7)
    frames = {}
    for mode, count in [('observe', 1), ('average', 2), ('sum', 2)]:
        directory = tmp_path / mode
        log = run_gpumd(directory, executable, atoms, [model] * count,
                        combined_commands(mode, step_size=1e-8, steps=1))
        assert 'Try to use 3 GPUs for the NEP part.' in log
        frames[mode] = read(directory / 'observer.xyz')
    reference = frames['observe']
    for mode, factor in [('average', 1), ('sum', 2)]:
        frame = frames[mode]
        np.testing.assert_allclose(frame.get_potential_energy(),
                                   factor * reference.get_potential_energy(),
                                   **TOLERANCES['energy'])
        np.testing.assert_allclose(frame.get_forces(), factor * reference.get_forces(),
                                   rtol=2e-5, atol=5e-4)
        np.testing.assert_allclose(frame.info['virial'] / frame.get_volume(),
                                   factor * reference.info['virial'] / reference.get_volume(),
                                   **TOLERANCES['virial'])
