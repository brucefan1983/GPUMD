"""Regression of slab electrostatics with fixed and environment-dependent charges."""

import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.fast

MODELS = ('qnep1', 'qnep2', 'qnep3', 'qnep3_vdw')
SPECIES = ('H', 'O', 'H', 'O', 'H', 'O')
POSITIONS = np.array([
    [0.9, 1.3, 9.0], [2.5, 1.1, 12.1], [8.0, 1.7, 8.7],
    [4.1, 4.2, 12.8], [3.3, 4.5, 9.2], [7.4, 2.4, 11.9],
])


def write_model(directory, model, fixed):
    # The same two-element network is used for every boundary condition.
    weights = np.array([
        [0.32, 0.10, -0.08, 0.12, -0.09, 0.07, 0.04, -0.03, 0.02],
        [-0.19, 0.24, 0.05, 0.09, 0.06, -0.05, 0.03, 0.07, -0.02],
        [0.11, -0.13, 0.19, -0.08, 0.04, 0.07, -0.04, 0.02, 0.09],
        [0.15, 0.03, -0.11, 0.06, 0.04, -0.07, 0.02, -0.03, 0.08],
    ])
    parameters = []
    for t, charge_head in enumerate(((1.4, 0.25, -0.18, 0.13), (-1.6, 0.20, -0.12, -0.2))):
        parameters.extend((weights * (0 if fixed else 1 + 0.1*t)).ravel())
        parameters.extend((-0.65, 0.15, -0.25, 0.35))
        parameters.extend((0.07, -0.08, 0.05, 0.03))
        parameters.extend(charge_head)
        if model == 'qnep3_vdw':
            parameters.extend((0.15, -0.1, 0.04, 0.09))
    parameters.extend((2.3, 0.0))
    for scale in (1.0, 0.6):
        for pair in range(4):
            parameters.extend(scale * (0.85 + 0.08*pair) * np.array(
                [0.74, 0.11, -0.08, 0.21, 0.35, 0.09, 0.13, -0.15, 0.26]))
    (directory / 'nep.txt').write_text(
        f'nep 2 H O\nformat_version 1\nmodel {model}\ncutoff 6 4 128 128\n'
        'n_max 2 2\nbasis_size 2 2\nl_max 2 0 0 0 0 0 0\nann 4 0\nenergy_reference 0 0\n'
        f'@ parameters {len(parameters)}\n' + ''.join(f'{x:.9g}\n' for x in parameters) +
        '@ q_scaler 9\n' + '1\n'*9)
    (directory / 'nep.in').write_text(
        f'model {model}\ntype 2 H O\ncutoff 6 4\nn_max 2 2\nbasis_size 2 2\n'
        'l_max 2 0 0 0 0 0 0\nneuron 4\nprediction 1\nnep_compile off\nbatch 256\n'
        'lambda_q 0\nlambda_z 0\n')


def xyz(cell, positions, pbc, charge=0):
    lattice = ' '.join(f'{x:.17g}' for x in cell.ravel())
    atoms = ''.join(f'{s} ' + ' '.join(f'{x:.17g}' for x in r) + ' 0 0 0\n'
                    for s, r in zip(SPECIES, positions))
    return (f'{len(SPECIES)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3:force:R:3 '
            f'energy=0 virial="0 0 0 0 0 0 0 0 0" pbc="{pbc}" charge={charge}\n' + atoms)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('fixed', [True, False], ids=['fixed-charge', 'dynamic-charge'])
def test_slab_correction(tmp_path, nep_command, model, fixed):
    write_model(tmp_path, model, fixed)
    c, s = np.cos(0.19), np.sin(0.19)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    orth = np.diag([9.7, 10.3, 29.3])
    skew = orth.copy()
    skew[1, 0] = 2.3
    skew = skew @ rotation.T
    pos = POSITIONS @ rotation.T
    frames = [(orth, POSITIONS), (skew, pos)]
    h, eps = 0.02, 0.004
    if not fixed:
        for d in range(3):
            for step in (-h, h):
                moved = pos.copy()
                moved[0, d] += step
                frames.append((skew, moved))
        for step in (-eps, eps):
            shear = np.eye(3)
            shear[0, 1] = step  # y' = y + step*x
            frames.append((skew @ shear, pos @ shear))
    (tmp_path / 'train.xyz').write_text(''.join(
        xyz(cell, r, pbc) for cell, r in frames for pbc in ('T T T', 'T T F')))
    run = subprocess.run([nep_command], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    n = len(SPECIES)
    energy = np.loadtxt(tmp_path / 'energy_train.out', ndmin=2)[:, 0].reshape(-1, 2)*n
    force = np.loadtxt(tmp_path / 'force_train.out', ndmin=2)[:, :3].reshape(-1, 2, n, 3)
    virial = np.loadtxt(tmp_path / 'virial_train.out', ndmin=2)[:, :6].reshape(-1, 2, 6)*n
    charge = np.loadtxt(tmp_path / 'charge_train.out').reshape(-1, 2, n)
    de = energy[:, 1] - energy[:, 0]
    df = force[:, 1] - force[:, 0]
    dw = virial[:, 1] - virial[:, 0]
    np.testing.assert_allclose(charge[:, 0], charge[:, 1], atol=4e-5, rtol=0)
    for i, (cell, r) in enumerate(frames):
        q = charge[i, 1] - charge[i, 1].mean()
        moment = q @ (r[:, 2] - r[:, 2].mean())
        factor = 2*np.pi*14.399645/abs(np.linalg.det(cell))
        e = factor*moment**2
        assert abs(moment)/n > 0.1
        assert de[i]/n == pytest.approx(e/n, abs=5e-5, rel=5e-4)
        if fixed:
            expected = np.zeros_like(r)
            expected[:, 2] = -2*factor*moment*q
            np.testing.assert_allclose(df[i], expected, atol=4e-4, rtol=5e-4)
            np.testing.assert_allclose(dw[i]/n, np.array([e, e, -e, 0, 0, 0])/n,
                                       atol=4e-4, rtol=5e-4)
    if not fixed:
        fd = -(de[3:8:2] - de[2:8:2])/(2*h)
        assert np.max(np.abs(df[1, :, :2])) > 0.002
        np.testing.assert_allclose(df[1, 0], fd, atol=1.2e-3, rtol=0.008)
        assert dw[1, 3] == pytest.approx(-(de[9]-de[8])/(2*eps), abs=5e-3, rel=0.01)


@pytest.mark.parametrize('charge,tilt,expected', [
    (1, 0, 'Slab correction requires charge=0.'),
    (0, 0.2, 'Slab requires in-plane a and b vectors'),
])
def test_invalid_slab(tmp_path, nep_command, charge, tilt, expected):
    write_model(tmp_path, 'qnep3', True)
    cell = np.diag([9.7, 10.3, 29.3])
    cell[0, 2] = tilt
    (tmp_path / 'train.xyz').write_text(xyz(cell, POSITIONS, 'T T F', charge))
    run = subprocess.run([nep_command], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert run.returncode != 0
    assert expected in run.stderr, run.stdout + run.stderr
