"""Train GNEP, then read its model independently with GPUMD and GNEP."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.common.runtime import require_executable

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def gnep():
    binary = Path(os.environ.get('GNEP_COMMAND', ROOT / 'src/gnep')).resolve()
    if not binary.exists() and 'GNEP_COMMAND' not in os.environ:
        pytest.skip('Build the optional gnep target')
    return require_executable(binary)


@pytest.mark.parametrize('zbl', ['', 'zbl 2.0\nuse_typewise_cutoff_zbl 0.65\n'])
def test_gnep_model_roundtrip(tmp_path, gpumd_command, gnep, zbl):
    frames = (ROOT / 'examples/nep_train/train.xyz').read_text().splitlines(keepends=True)
    atoms = int(frames[0])
    (tmp_path / 'train.xyz').write_text(''.join(frames[:4 * (atoms + 2)]))
    (tmp_path / 'model.xyz').write_text(''.join(frames[:atoms + 2]))
    settings = """type 2 Te Pb
cutoff 6 4
n_max 4 3
basis_size 8 6
l_max 4
neuron 30
batch 4
epoch 10
lambda_v 0
seed 42
""" + zbl
    config = tmp_path / 'gnep.in'
    config.write_text(settings)
    subprocess.run([gnep], cwd=tmp_path, check=True)
    model = tmp_path / 'nep.txt'
    text = model.read_text()
    assert text.startswith('nep 2 Te Pb\nformat_version 1\nmodel nep\n')
    assert ('\nzbl ' in text) == bool(zbl)

    def predictions():
        energy = np.loadtxt(tmp_path / 'energy_train.out')[:, 0]
        forces = np.loadtxt(tmp_path / 'force_train.out')[:, :3]
        assert energy.shape == (4,) and forces.shape == (4 * atoms, 3)
        assert np.isfinite(energy).all() and np.isfinite(forces).all()
        return energy, forces

    energy, forces = predictions()
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\nvelocity 1\nensemble nve\ntime_step 0\n'
        'dump_xyz 1 dump.xyz force precision double\nrun 1\n'
    )
    subprocess.run([gpumd_command], cwd=tmp_path, check=True)
    dump = tmp_path / 'dump.xyz'
    md_energy = float(re.search(r'energy=(\S+)', dump.read_text().splitlines()[1])[1])
    md_forces = np.loadtxt(dump, skiprows=2, usecols=(4, 5, 6))
    assert abs(md_energy / atoms - energy[0]) < 1e-5
    np.testing.assert_allclose(md_forces, forces[:atoms], atol=1e-4, rtol=0, equal_nan=False)

    config.write_text(settings + 'prediction 1\n')
    for name in ('energy_train.out', 'force_train.out'):
        (tmp_path / name).unlink()
    subprocess.run([gnep], cwd=tmp_path, check=True)
    read_energy, read_forces = predictions()
    np.testing.assert_allclose(read_energy, energy, atol=1e-5, rtol=0)
    np.testing.assert_allclose(read_forces, forces, atol=1e-4, rtol=0)

    for invalid in (text.replace('Te Pb', 'Pb Te'), text.rsplit('\n', 2)[0]):
        model.write_text(invalid)
        result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode != 0 and 'nep.txt:' in result.stderr


def test_gnep_mixed_gradient(tmp_path, gnep):
    """Check a complete Adam step and, in diagnostic builds, every gradient."""
    positions = np.array([[1., 1., 1.], [2.5, 1.2, 1.3], [1.4, 3., 2.]])
    (tmp_path / 'train.xyz').write_text(
        '3\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-1 virial="1 2 3 2 4 5 3 5 6"\n'
        + ''.join(f'Ge {x} {y} {z} 0 0 0\n' for x, y, z in positions)
    )
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        'lambda_shear 2\nbatch 1\nepoch 1\nstop_lr 0.001\nseed 42\n'
    )
    initial = np.array([0.4, -0.3, 0.2, 0.1, 0.7, 0.2, 0.8, -0.6])
    restart = tmp_path / 'gnep.restart'
    np.savetxt(restart, initial)
    subprocess.run([gnep], cwd=tmp_path, check=True)
    scales = np.array((tmp_path / 'nep.txt').read_text().splitlines()[-3:], float)

    def energy(r, params):
        wr, w1, w2, b, w, bias, cr, ca = params
        dr = r[:, None] - r[None, :]
        distance = np.sqrt((dr ** 2).sum(axis=2) + np.eye(3))
        cutoff = (1 + np.cos(np.pi * distance / 4)) / 2
        np.fill_diagonal(cutoff, 0)
        radial = cr * cutoff.sum(axis=1)
        # Evaluate the l=1,2 invariants independently via the addition theorem.
        unit = dr / distance[:, :, None]
        cosine = unit @ unit.transpose(0, 2, 1)
        pairs = ca ** 2 * cutoff[:, :, None] * cutoff[:, None, :] / (4 * np.pi)
        q1 = 3 * (pairs * cosine).sum(axis=(1, 2))
        q2 = 5 * (pairs * (3 * cosine ** 2 - 1) / 2).sum(axis=(1, 2))
        z = wr * scales[0] * radial + w1 * scales[1] * q1 + w2 * scales[2] * q2 - b
        return (w * np.tanh(z) - bias).sum()

    def loss(params):
        # Complex-step coordinate derivatives avoid cancellation in the outer difference.
        force = np.array([
            -energy(positions + 1e-20j * axis.reshape(3, 3), params).imag / 1e-20
            for axis in np.eye(9)
        ]).reshape(3, 3)
        virial = (positions.T @ force)[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
        diff = (virial - [1, 4, 6, 2, 5, 3]) / 3
        diff[3:] *= 2
        de = (energy(positions, params) + 1) / 3
        return de ** 2 + 2 * np.mean(force ** 2) + 0.1 * np.mean(diff ** 2)

    gradient = np.array([
        (loss(initial + h) - loss(initial - h)) / 2e-5 for h in 1e-5 * np.eye(len(initial))
    ])
    expected = initial - 0.001 * gradient / (np.abs(gradient) + 1e-8)
    np.testing.assert_allclose(np.loadtxt(restart), expected, atol=1e-7, rtol=0, equal_nan=False)
    diagnostic = tmp_path / 'gnep_diagnostic_global_gradient.txt'
    if diagnostic.exists():
        np.testing.assert_allclose(
            np.loadtxt(diagnostic), gradient, atol=1e-6, rtol=5e-5, equal_nan=False
        )


def test_gnep_isolated_atom(tmp_path, gnep):
    """With no neighbours only the hidden bias, output weight and type bias can learn."""
    (tmp_path / 'train.xyz').write_text(
        '1\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-0.25\nGe 10 10 10 0 0 0\n'
    )
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        'batch 1\nepoch 1\nstop_lr 0.001\nseed 42\n'
    )
    initial = np.array([0.4, -0.3, 0.2, 0.1, 0.7, 0.2, 0.8, -0.6])
    restart = tmp_path / 'gnep.restart'
    np.savetxt(restart, initial)
    subprocess.run([gnep], cwd=tmp_path, check=True)
    h = np.tanh(-initial[3])
    de = 2 * (initial[4] * h - initial[5] + 0.25)
    gradient = de * np.array([0, 0, 0, -initial[4] * (1 - h * h), h, -1, 0, 0])
    expected = initial - 0.001 * gradient / (np.abs(gradient) + 1e-8)
    np.testing.assert_allclose(np.loadtxt(restart), expected, atol=1e-7, rtol=0, equal_nan=False)
    scales = np.array((tmp_path / 'nep.txt').read_text().splitlines()[-3:], float)
    np.testing.assert_array_equal(scales, np.ones(3))
    diagnostic = tmp_path / 'gnep_diagnostic_global_gradient.txt'
    if diagnostic.exists():
        np.testing.assert_allclose(
            np.loadtxt(diagnostic), gradient, atol=1e-6, rtol=5e-5, equal_nan=False
        )


def test_gnep_single_atom_periodic_scaling(tmp_path, gnep):
    """Opposite periodic images cancel odd harmonics even in a sheared cell."""
    frames = [
        '1\nLattice="3.2 0 0 0 3.1 0 0 0.12 3.19" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-1\nGe 1.58 1.72 1.92 0 0 0\n',
        '1\nLattice="3.08 0 0 -0.2 3.31 0 0 0.013 3.05" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-2\nGe 1.55 2.06 1.54 0 0 0\n',
    ]
    (tmp_path / 'train.xyz').write_text(''.join(frames))
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 6 4\nn_max 0 0\nbasis_size 0 0\nl_max 4\nneuron 1\n'
        'batch 1\nepoch 1\nseed 42\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True)
    scales = np.array((tmp_path / 'nep.txt').read_text().splitlines()[-5:], float)
    assert np.isfinite(scales).all() and (scales > 0).all()
    np.testing.assert_array_equal(scales[[1, 3]], [1, 1])
    assert (scales[[2, 4]] != 1).all()
    assert np.isfinite(np.loadtxt(tmp_path / 'gnep.restart')).all()
