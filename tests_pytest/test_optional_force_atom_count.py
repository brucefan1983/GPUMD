"""Opt-in differential checks for NNAP and DeePMD after the atom-count refactor.

Use the same external library/model versions for both executables. These tests
require explicit backend-enabled binaries; ordinary pytest runs skip them.
"""

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from test_force_atom_count import snapshot

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
FIELDS = {'pos': 3, 'forces': 3, 'energy_atom': 1, 'virial': 9}
TOL = dict(rtol=1e-4, atol=3e-5)


def binaries(backend):
    prefix = f'GPUMD_P6_{backend.upper()}'
    values = [os.environ.get(f'{prefix}_{role}') for role in ('BASELINE', 'CANDIDATE')]
    if not any(values):
        pytest.skip(f'Set {prefix}_BASELINE and {prefix}_CANDIDATE to opt in')
    assert all(values), f'Both {prefix} executables are required'
    pair = [Path(value).resolve() for value in values]
    assert all(p.is_file() and os.access(p, os.X_OK) for p in pair), pair
    assert not pair[0].samefile(pair[1]), 'The optional backend comparison needs two binaries'
    return pair


def write_xyz(path, symbols, positions, cell, pbc=(True, True, True)):
    lattice = ' '.join(f'{v:.17g}' for v in np.asarray(cell).ravel())
    flags = ' '.join('T' if p else 'F' for p in pbc)
    with path.open('w') as stream:
        stream.write(f'{len(symbols)}\nLattice="{lattice}" pbc="{flags}" '
                     'Properties=species:S:1:pos:R:3:vel:R:3\n')
        for symbol, r in zip(symbols, positions):
            stream.write(symbol + ' ' + ' '.join(f'{v:.17g}' for v in r) + ' 0 0 0\n')


def nnap_input(directory, n, zbl):
    # Distorted 4x4x4 FCC cluster; padding keeps the box above 2*(rc+skin).
    # The additional atom is a surface neighbor, not an isolated zero-force tail.
    basis = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    positions = [4 + 3.65 * (np.array([i, j, k]) + offset)
                 for i in range(4) for j in range(4) for k in range(4) for offset in basis]
    positions.append(np.array([4 + 4 * 3.65, 4, 4]))
    positions = np.asarray(positions[:n])
    positions += np.random.default_rng(2026).uniform(-.025, .025, (n, 3))
    positions[-1] += [.13, -.09, .06]
    write_xyz(directory / 'model.xyz', ['Cu'] * n, positions, np.eye(3) * 25)
    (directory / 'nnap.txt').write_text(
        ('nnap_zbl 1 Cu\nzbl 1.5 3.0\n' if zbl else 'nnap 1 Cu\n') + 'nn_max 400\n')
    shutil.copyfile(ROOT / 'potentials/nnap/Cu.json', directory / 'Cu.json')
    return 'potential nnap.txt Cu.json', n


def dp_input(directory, repeat):
    # Use the caller's compatible frozen model/settings (the repo has no DP weights).
    from ase.io import read

    example = ROOT / 'examples/gpumd_dp_pytorch'
    model = Path(os.environ['GPUMD_P6_DP_MODEL']).resolve()
    settings = Path(os.environ.get('GPUMD_P6_DP_SETTINGS', example / 'dp_settings.txt')).resolve()
    xyz = Path(os.environ.get('GPUMD_P6_DP_XYZ', example / 'model.xyz')).resolve()
    atoms = read(xyz, index=0).repeat((repeat,) * 3)
    atoms.rattle(stdev=.02, seed=2026)
    write_xyz(directory / 'model.xyz', atoms.get_chemical_symbols(), atoms.positions,
              atoms.cell.array, atoms.pbc)
    shutil.copyfile(settings, directory / 'dp.txt')
    # Keep the extension so DeePMD can select the backend.
    filename = 'frozen_model' + model.suffix
    (directory / filename).symlink_to(model)
    return f'potential dp.txt {filename}', len(atoms)


def evaluate(directory, binary, potential, n):
    commands = [potential, 'ensemble nve', 'time_step 0',
                'dump_xyz 1 snapshot.xyz precision double force potential virial', 'run 1']
    (directory / 'run.in').write_text('\n'.join(commands) + '\n')
    with (directory / 'run.log').open('w') as log:
        result = subprocess.run([str(binary)], cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, timeout=300)
    assert result.returncode == 0, (directory / 'run.log').read_text(errors='replace')
    _, data = snapshot(directory / 'snapshot.xyz', n)
    for key, width in FIELDS.items():
        assert data[key].shape == (n, width), key
        if key != 'pos':
            assert np.max(np.abs(data[key])) > 1e-8, key
    assert np.linalg.norm(data['forces'][-1]) > 1e-8, 'The last atom must exercise force evaluation'
    return data


def compare(tmp_path, backend, prepare):
    baseline, candidate = binaries(backend)
    inputs = tmp_path / 'input'
    inputs.mkdir()
    potential, n = prepare(inputs)
    outputs = []
    for label, binary in [('baseline', baseline), ('candidate', candidate)]:
        directory = tmp_path / label
        shutil.copytree(inputs, directory, symlinks=True)
        outputs.append(evaluate(directory, binary, potential, n))
    for key in FIELDS:
        np.testing.assert_allclose(outputs[1][key], outputs[0][key], **TOL, err_msg=key)


@pytest.mark.parametrize('n', [255, 256, 257])
@pytest.mark.parametrize('zbl', [False, True], ids=['nnap', 'nnap_zbl'])
def test_nnap_force_atom_count(tmp_path, n, zbl):
    compare(tmp_path, 'nnap', lambda d: nnap_input(d, n, zbl))


@pytest.mark.parametrize('repeat', [1, 3], ids=['original', 'replicated'])
def test_dp_force_atom_count(tmp_path, repeat):
    compare(tmp_path, 'dp', lambda d: dp_input(d, repeat))
