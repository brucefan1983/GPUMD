import shutil
import subprocess

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read
from calorine.gpumd import write_xyz

from conftest import MODELS_DIR, REPO_ROOT

pytestmark = pytest.mark.fast

BOLTZMANN = 8.617343e-5
TIME_UNIT = 1.018051e1
PRESSURE_UNIT = 1.602177e2
KAPPA_UNIT = 1.573769e5
FINAL_TEMPERATURE = 600.0


def _run(directory, gpumd_command, commands, steps, final_temperature=FINAL_TEMPERATURE,
         grouped=False):
    directory.mkdir()
    atoms = bulk('C', 'diamond', a=3.567, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=1)
    groups = [[list(range(i, i + 2)) for i in range(0, len(atoms), 2)]] if grouped else None
    write_xyz(str(directory / 'model.xyz'), atoms, groupings=groups)
    if grouped:
        (directory / 'bead_name.txt').write_text('C\n' * len(atoms))
    run = [
        f'potential {MODELS_DIR / "nep_C.txt"}',
        'velocity 300 seed 7',
        f'ensemble nvt_ber 300 {final_temperature} 100',
        'time_step 1',
        *commands,
        'dump_thermo 1',
        f'run {steps}',
    ]
    (directory / 'run.in').write_text('\n'.join(run) + '\n')
    result = subprocess.run([gpumd_command], cwd=directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return atoms


@pytest.mark.parametrize('command,filename,components,temperature_power,conversion', [
    ('compute_hac 1 4 1', 'hac.out', 5, 2, KAPPA_UNIT / TIME_UNIT),
    ('compute_viscosity 1 4', 'viscosity.out', 9, 1, PRESSURE_UNIT * 1.0e-6),
])
def test_correlation_final_temperature(tmp_path, gpumd_command, command, filename,
                                       components, temperature_power, conversion):
    directory = tmp_path / 'ramp'
    atoms = _run(directory, gpumd_command, [command], 8)
    data = np.loadtxt(directory / filename)
    assert data.shape == (4, 1 + 2 * components)
    assert np.isfinite(data).all()
    correlation = data[:, 1:1 + components]
    integral = data[:, 1 + components:]
    factor = conversion * 0.5 / (BOLTZMANN * FINAL_TEMPERATURE**temperature_power
                                 * atoms.get_volume())
    expected = np.zeros_like(integral)
    expected[1:] = np.cumsum(correlation[1:] + correlation[:-1], axis=0) * factor
    assert np.max(np.abs(expected)) > 0.0
    np.testing.assert_allclose(integral, expected, rtol=2e-8, atol=1e-12)


@pytest.mark.parametrize('command,filename', [
    ('compute_hnemd 1 0.001 0 0', 'kappa.out'),
    ('compute_hnemdec 0 1 0.001 0 0', 'onsager.out'),
])
def test_driven_transport_final_temperature(tmp_path, gpumd_command, command, filename):
    for name, temperature in [('constant', 300), ('ramp', 600)]:
        _run(tmp_path / name, gpumd_command, [command], 1, temperature)
    constant = np.loadtxt(tmp_path / 'constant' / filename)
    ramp = np.loadtxt(tmp_path / 'ramp' / filename)
    assert np.isfinite(constant).all() and np.isfinite(ramp).all()
    scale = np.max(np.abs(constant))
    assert scale > 1e-10
    np.testing.assert_allclose(ramp * 2, constant, rtol=2e-4, atol=2e-5 * scale)
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'constant' / 'thermo.out'),
                               np.loadtxt(tmp_path / 'ramp' / 'thermo.out'),
                               rtol=1e-5, atol=1e-5)


def test_coarse_graining_final_temperature(tmp_path, gpumd_command):
    for name, temperature in [('constant', 300), ('ramp', 600)]:
        atoms = _run(tmp_path / name, gpumd_command, ['dump_cg 1 0'], 1, temperature,
                     grouped=True)
    constant = read(tmp_path / 'constant' / 'train.xyz')
    ramp = read(tmp_path / 'ramp' / 'train.xyz')
    assert len(constant) == len(ramp) == len(atoms) // 2
    np.testing.assert_allclose(ramp.positions, constant.positions, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ramp.get_forces(), constant.get_forces(), rtol=1e-4, atol=1e-4)
    expected = np.eye(3) * (len(atoms) - len(ramp)) * BOLTZMANN * 300
    np.testing.assert_allclose(ramp.info['virial'] - constant.info['virial'], expected,
                               rtol=1e-4, atol=1e-4)


def test_ionic_conductivity_final_temperature(tmp_path, gpumd_command):
    directory = tmp_path / 'ic'
    steps, lags = 8, 4
    atoms = _run(directory, gpumd_command, [
        f'compute_ic 1 {lags} 0 1',
        'dump_xyz 1 positions.xyz precision double unwrapped_position_only',
    ], steps)
    positions = np.array([a.positions for a in read(directory / 'positions.xyz', index=':')])
    assert positions.shape == (steps, len(atoms), 3)
    ends = np.arange(lags - 1, steps)
    msd = np.array([np.sum((positions[ends] - positions[ends - lag])**2, axis=(0, 1))
                    for lag in range(lags)])
    factor = 1.602176634e7 * 0.5 / (atoms.get_volume() * BOLTZMANN * FINAL_TEMPERATURE
                                    * len(ends))
    expected = np.zeros((lags, 3))
    expected[1:] = np.diff(msd, axis=0) * factor
    data = np.loadtxt(directory / 'ic.out')
    assert data.shape == (lags, 4)
    assert np.isfinite(data).all() and np.max(np.abs(expected)) > 0
    np.testing.assert_allclose(data[:, 0], np.arange(lags) * 0.001, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(data[:, 1:], expected, rtol=2e-5, atol=1e-5)


def test_mc_schedule_across_runs(tmp_path, gpumd_command):
    fixtures = REPO_ROOT / 'tests_regression' / 'gpumd' / 'fixtures'
    model = fixtures / 'models' / 'observer_PbTe.txt'
    shutil.copyfile(fixtures / 'systems' / 'observer_pbte_250.xyz', tmp_path / 'model.xyz')
    run = [
        f'potential {model}',
        'velocity 300 seed 7',
        'time_step 0.1',
        'ensemble nvt_ber 300 300 100',
        'mc canonical 2 4 200 500',
        'run 7',
        'ensemble nvt_ber 300 300 100',
        'mc canonical 3 4 500 200',
        'run 10',
        'ensemble nvt_ber 300 300 100',
        'run 5',
    ]
    (tmp_path / 'run.in').write_text('\n'.join(run) + '\n')
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    data = np.loadtxt(tmp_path / 'mcmd.out')
    assert data.shape == (6, 2)
    np.testing.assert_array_equal(data[:, 0], [2, 4, 6, 3, 6, 9])
    assert np.isfinite(data).all()
    assert ((data[:, 1] >= 0) & (data[:, 1] <= 1)).all()
