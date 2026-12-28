"""Tests of NEP training and prediction outputs.

A training run with several batches reorders the structures before it cuts them into batches, and
every *_train.out file still lists them in the order of train.xyz, which is how a reader pairs a row
with its structure. Training writes the files every 1000 generations.
"""
import shutil
import subprocess

import numpy as np
import pytest
from ase.io import read

from conftest import REPO_ROOT, TRAINING_DIR

pytestmark = pytest.mark.fast

KEYWORDS = {
    'type': '3 Ba Ti O',
    'cutoff': '6 4',
    'n_max': '4 4',
    'basis_size': '8 8',
    'l_max': '4 0 0',
    'neuron': '10',
    'lambda_f': '1.0',
    'lambda_v': '0.1',
    'population': '10',
    'generation': '1000',
    'output_interval': '500',
    'seed': '1',
}


def test_train_outputs_of_a_training_run_follow_train_xyz(tmp_path, nep_command):
    shutil.copy(TRAINING_DIR / 'train.xyz', tmp_path / 'train.xyz')
    keywords = dict(KEYWORDS, batch='2')
    (tmp_path / 'nep.in').write_text(''.join(f'{key} {value}\n'
                                             for key, value in keywords.items()))
    result = subprocess.run(
        [nep_command], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr

    frames = read(tmp_path / 'train.xyz', index=':')
    energies = np.loadtxt(tmp_path / 'energy_train.out', ndmin=2)
    reference = [frame.get_potential_energy() / len(frame) for frame in frames]
    assert np.allclose(energies[:, 1], reference, atol=1e-4)
    forces = np.loadtxt(tmp_path / 'force_train.out', ndmin=2)
    assert np.allclose(forces[:, 3:6], np.vstack([frame.arrays['force'] for frame in frames]),
                       atol=1e-4)


@pytest.mark.parametrize('mode', [1, 2])
def test_temperature_descriptor(tmp_path, nep_command, mode):
    model = REPO_ROOT / 'tests/regression/gpumd/fixtures/potentials/temperature_F_nep.txt'
    shutil.copy(model, tmp_path / 'nep.txt')
    (tmp_path / 'nep.in').write_text(
        'type 1 F\nmodel nep_temperature\ncutoff 6 5\nn_max 4 4\nbasis_size 8 8\n'
        f'l_max 4 1 0\nneuron 10\nprediction 1\noutput_descriptor {mode}\n'
    )
    (tmp_path / 'train.xyz').write_text(''.join(
        f'2\nLattice="20 0 0 0 20 0 0 0 20" energy=0 temperature={temperature} '
        'Properties=species:S:1:pos:R:3:force:R:3\nF 5 5 5 0 0 0\nF 7 5 5 0 0 0\n'
        for temperature in (300, 600)
    ))
    result = subprocess.run([nep_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

    q = np.loadtxt(tmp_path / 'descriptor.out')
    assert q.shape == (2 * mode, 31)
    np.testing.assert_allclose(q[:mode, :-1], q[mode:, :-1], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(q[:, -1], np.repeat([0.3, 0.6], mode))
    energies = np.loadtxt(tmp_path / 'energy_train.out')
    np.testing.assert_allclose(energies[:, 0], [0.6101976, 0.5962321], rtol=1e-5)
