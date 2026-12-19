"""Train GNEP, then read its model independently with GPUMD and GNEP."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.common.runtime import require_executable

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('zbl', ['', 'zbl 2.0\nuse_typewise_cutoff_zbl 0.65\n'])
def test_gnep_model_roundtrip(tmp_path, gpumd_command, zbl):
    binary = Path(os.environ.get('GNEP_COMMAND', ROOT / 'src/gnep')).resolve()
    if not binary.exists() and 'GNEP_COMMAND' not in os.environ:
        pytest.skip('Build the optional gnep target to test model export')
    gnep = require_executable(binary)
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
