"""Differential coverage of ordinary NEP-family and reciprocal-space force paths.

The P4 runner supplies a frozen GPUMD baseline. Both executables consume byte-
identical model and structure files. Standalone pytest runs also check shapes,
finite values and nonzero forces without requiring a second executable.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from spin_fixtures import FIXTURE as SPIN_FIXTURE, write_xyz as write_spin_xyz
from test_classical_ilp_atom_count import write_model as write_xyz
from test_force_atom_count import execute, force_binary, snapshot
from test_qnep_slab import SPECIES, write_model as write_charge_model
from test_qnep_slab_md import geometry as slab_geometry

pytestmark = pytest.mark.fast
ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / 'tests_regression/gpumd/fixtures'
MODELS = ROOT / 'tests_pytest/fixtures/models'
CHARGE_MODELS = ('qnep1', 'qnep2', 'qnep3', 'qnep3_vdw')
KSPACE_MODELS = CHARGE_MODELS + ('nep_vdw',)
TOL = dict(rtol=1e-4, atol=3e-5)  # Existing FP32 transform/force tolerance.
WIDTHS = {'pos': 3, 'forces': 3, 'energy_atom': 1, 'virial': 9,
          'charge': 1, 'bec': 9, 'spin': 3, 'mforce': 3}


def clusters(small, motif, species):
    # 65 active atoms, including a non-isolated last atom. The small cell is
    # narrower than twice the buffered radial cutoff; the large cell is not.
    cell = np.diag([10., 24., 24.] if small else [24., 24., 24.])
    shape = (2, 4, 3) if small else (3, 3, 3)
    spacing = np.array([4.5, 5., 6.] if small else [6., 6., 6.])
    positions, symbols = [], []
    for index in np.ndindex(*shape):
        center = 2. + spacing * index
        positions.extend(center + motif)
        symbols.extend(species)
        if len(symbols) >= 65:
            break
    return cell, np.asarray(positions[:65]), symbols[:65]


def prepare_nep(directory, small, temperature=False, d3=False):
    symbol = 'F' if temperature else 'C'
    motif = np.array([[0, 0, 0], [1.47, 0, 0], [.57, 1.28, .25]])
    cell, pos, species = clusters(small, motif, [symbol] * 3)
    write_xyz(directory, species, pos, cell, 'T T T', np.zeros_like(pos))
    model = (REG / 'potentials/temperature_F_nep.txt' if temperature else
             MODELS / 'nep_C.txt').read_text()
    if not temperature:
        model = add_zbl(model)
    (directory / 'nep.txt').write_text(model)
    commands = ['potential nep.txt']
    if d3:
        # Exercise the D3 small/large paths and the element validation in D3(0).
        commands.append('dftd3 pbe 6 4 ' + ('bj' if small else 'zero'))
    if temperature:
        commands += ['velocity 300 seed 2026', 'ensemble nvt_ber 300 380 20',
                     'time_step 1e-20']
    else:
        commands += ['ensemble nve', 'time_step 0']
    return len(species), commands


def add_zbl(model):
    assert not any(line.startswith('zbl ') for line in model.splitlines())
    return model.replace('@ parameters ', 'zbl 1 2\n@ parameters ', 1)


def model_blocks(text):
    header, rest = text.split('@ parameters ', 1)
    values, scaler = rest.split('@ q_scaler ', 1)
    count, *parameters = values.split()
    dimension, *scales = scaler.split()
    assert len(parameters) == int(count) and len(scales) == int(dimension)
    return header, parameters, scales


def save_model(path, header, parameters, scales):
    path.write_text(header + f'@ parameters {len(parameters)}\n' +
                    '\n'.join(map(str, parameters)) + '\n' +
                    f'@ q_scaler {len(scales)}\n' + '\n'.join(map(str, scales)) + '\n')


def write_kspace_model(directory, model, zbl=True):
    # Reuse the pre-existing deterministic charge/vdW regression fixture.
    write_charge_model(directory, 'qnep3_vdw' if model == 'nep_vdw' else model, False)
    path = directory / 'nep.txt'
    if model == 'nep_vdw':
        # Version-1 ANN layout: W0 (4x9), b0 (4), energy (4), charge (4),
        # C6 (4), per element, then sqrt_epsilon_inf and the energy bias.
        # Remove only the two charge heads and sqrt_epsilon_inf.
        header, p, q = model_blocks(path.read_text())
        assert len(p) == 178 and len(q) == 9
        neutral = p[:44] + p[48:52] + p[52:96] + p[100:104] + p[105:]
        assert len(neutral) == 169
        save_model(path, header.replace('model qnep3_vdw\n', 'model nep_vdw\n'), neutral, q)
    if zbl:
        path.write_text(add_zbl(path.read_text()))


def prepare_kspace(directory, model, small, solver, slab=False, d3=False):
    write_kspace_model(directory, model, zbl=not slab)
    if slab:
        cell, pos = slab_geometry(large=not small)
        species = list(SPECIES) * (len(pos) // len(SPECIES))
    else:
        motif = np.array([[0, 0, 0], [1.05, 0, 0], [.2, .96, .17]])
        cell, pos, species = clusters(small, motif, ['O', 'H', 'H'])
    write_xyz(directory, species, pos, cell, 'T T F' if slab else 'T T T', np.zeros_like(pos))
    commands = ['potential nep.txt', 'kspace ' + solver]
    if d3:
        commands.append('dftd3 pbe 6 4')
    return len(species), commands + ['ensemble nve', 'time_step 0']


def write_wide_spin_model(path):
    # Keep the nontrivial spin network from the already exercised Fe-Ge model.
    # The expanded structural shape needs 51,840 bytes of shared angular state,
    # so the large-box path uses the fallback partial-force kernel.
    header, p, q = model_blocks((SPIN_FIXTURE / 'c3l2s2_fege.nep').read_text())
    old_struct, new_struct, old_hidden, num_types = 30, 103, 32, 2
    old_dim = len(q)
    assert old_dim == 64 and len(p) == 4801
    new_dim = new_struct + old_dim - old_struct
    hidden = old_hidden + 2
    old_stride = old_hidden * (old_dim + 2)
    old_ann = num_types * old_stride + 1
    spin_coefficients = p[old_ann + num_types**2 * (5 * 9 + 5 * 9):]
    assert len(spin_coefficients) == 216

    # Separate the spin response from the enlarged structural descriptor.
    # This avoids saturating all spin-sensitive neurons with structural inputs.
    params = []
    for t in range(num_types):
        block = np.asarray(p[t * old_stride:(t + 1) * old_stride], dtype=float)
        w0 = np.zeros((hidden, new_dim))
        w0[:old_hidden, new_struct:] = block[:old_hidden * old_dim].reshape(
            old_hidden, old_dim)[:, old_struct:]
        w0[old_hidden, :13] = 0.2
        w0[old_hidden + 1, 13:new_struct] = 0.08
        params.extend(w0.ravel())
        params.extend(block[old_hidden * old_dim:old_hidden * (old_dim + 1)])
        params.extend((0.05, -0.05))
        params.extend(block[old_hidden * (old_dim + 1):])
        params.extend((0.5, 0.5))
    params.append(p[old_ann - 1])
    rng = np.random.default_rng(2026)
    params.extend(rng.uniform(-0.15, 0.15, num_types**2 * (13 + 9 * 9)))
    params.extend(spin_coefficients)
    assert len(params) == num_types * hidden * (new_dim + 2) + 1 + 376 + 216
    header = header.replace('n_max 4 4\n', 'n_max 12 8\n')
    header = header.replace('basis_size 8 8\n', 'basis_size 0 8\n', 1)
    header = header.replace('l_max 4 2 0\n', 'l_max 8 2 1\n')
    header = header.replace('ann 32 0\n', f'ann {hidden} 0\n')
    save_model(path, header, params, [0.1] * new_struct + q[old_struct:])


def prepare_spin(directory, small, wide=False):
    motif = np.array([[0, 0, 0], [2.41, 0, 0], [.7, 2.22, .35]])
    cell, pos, species = clusters(small, motif, ['Fe'] * 3)
    if wide:
        write_wide_spin_model(directory / 'nep.txt')
    else:
        shutil.copyfile(SPIN_FIXTURE / 'c3l2s2_fege.nep', directory / 'nep.txt')
    spins = np.random.default_rng(2026).normal(size=(len(pos), 3))
    spins /= np.linalg.norm(spins, axis=1)[:, None]
    write_spin_xyz(directory / 'model.xyz', dict(types=species, positions=pos.tolist(),
                   spins=spins.tolist(), cell=cell.ravel(), pbc='T T T'))
    return len(species), ['potential nep.txt', 'velocity 1 seed 2026',
                          'ensemble nve', 'time_step 0']


def prepare_molecular(directory, solver):
    for source, target in [('chain.xyz', 'model.xyz'), ('chain.ff', 'forcefield.in'),
                           ('chain.top', 'topology.in')]:
        shutil.copyfile(REG / 'molecular' / source, directory / target)
    if solver == 'pppm':
        with (directory / 'forcefield.in').open('a') as f:
            f.write('\npppm 0.6\n')
    return 4, ['potential forcefield.in topology.in', 'velocity 75 seed 2026',
               'ensemble nve', 'time_step 0']


def evaluate(directory, binary, n, commands, extras, peratom):
    fields = ['pos', 'forces', 'energy_atom', *extras]
    if peratom:
        fields.append('virial')
    keywords = ['force', 'potential', *extras] + (['virial'] if peratom else [])
    execute(directory, binary, commands + ['dump_thermo 1',
            'dump_xyz 1 snapshot.xyz precision double ' + ' '.join(keywords), 'run 1'])
    _, data = snapshot(directory / 'snapshot.xyz', n)
    for field in fields:
        assert data[field].shape == (n, WIDTHS[field]), field
    for field in fields:
        if field != 'pos':
            assert np.max(np.abs(data[field])) > 1e-12, field
    assert np.linalg.norm(data['forces'][-1]) > 1e-12
    thermo = np.loadtxt(directory / 'thermo.out', ndmin=2)
    assert thermo.shape[0] == 1 and np.isfinite(thermo).all()
    return {**{field: data[field] for field in fields}, 'thermo': thermo}


def compare(tmp_path, binary, prepare, extras=(), peratom=True):
    inputs = tmp_path / 'input'
    inputs.mkdir()
    n, commands = prepare(inputs)
    baseline = os.environ.get('GPUMD_P4_BASELINE')
    if baseline:
        ref = tmp_path / 'baseline'
        shutil.copytree(inputs, ref)
        expected = evaluate(ref, Path(baseline), n, commands, extras, peratom)
    candidate = tmp_path / 'candidate'
    shutil.copytree(inputs, candidate)
    actual = evaluate(candidate, binary, n, commands, extras, peratom)
    if baseline:
        for field in actual:
            np.testing.assert_allclose(actual[field], expected[field], **TOL, err_msg=field)


@pytest.mark.parametrize('small', [False, True], ids=['large', 'small'])
@pytest.mark.parametrize('temperature', [False, True], ids=['nep_zbl_d3', 'temperature'])
def test_nep_force_count(tmp_path, force_binary, small, temperature):
    compare(tmp_path, force_binary,
            lambda d: prepare_nep(d, small, temperature, d3=not temperature))


@pytest.mark.parametrize('model', KSPACE_MODELS)
@pytest.mark.parametrize('small', [False, True], ids=['large', 'small'])
@pytest.mark.parametrize('solver', ['ewald', 'pppm 0.6'], ids=['ewald', 'pppm'])
def test_kspace_force_count(tmp_path, force_binary, model, small, solver):
    extras = ('charge', 'bec') if model in CHARGE_MODELS else ()
    compare(tmp_path, force_binary, lambda d: prepare_kspace(d, model, small, solver), extras)


@pytest.mark.parametrize('model', ['qnep3', 'qnep3_vdw', 'nep_vdw'])
def test_kspace_average_virial(tmp_path, force_binary, model):
    # No dump_xyz virial: PPPM must take the force-only + total reduction path.
    extras = ('charge', 'bec') if model in CHARGE_MODELS else ()
    compare(tmp_path, force_binary, lambda d: prepare_kspace(d, model, False, 'pppm 0.6'),
            extras, peratom=False)


@pytest.mark.parametrize('small', [False, True], ids=['large', 'small'])
def test_kspace_d3(tmp_path, force_binary, small):
    compare(tmp_path, force_binary,
            lambda d: prepare_kspace(d, 'qnep3', small, 'pppm 0.6', d3=True), ('charge', 'bec'))


@pytest.mark.parametrize('model', ['qnep3', 'qnep3_vdw'])
@pytest.mark.parametrize('small', [False, True], ids=['large', 'small'])
@pytest.mark.parametrize('solver', ['ewald', 'pppm 0.6'], ids=['ewald', 'pppm'])
def test_slab_force_count(tmp_path, force_binary, model, small, solver):
    compare(tmp_path, force_binary, lambda d: prepare_kspace(d, model, small, solver, slab=True),
            ('charge', 'bec'))


@pytest.mark.parametrize('small,wide', [(False, False), (True, False), (False, True)],
                         ids=['large', 'small', 'large_fallback'])
def test_spin_force_count(tmp_path, force_binary, small, wide):
    compare(tmp_path, force_binary, lambda d: prepare_spin(d, small, wide), ('spin', 'mforce'))


@pytest.mark.parametrize('solver', ['ewald', 'pppm'])
def test_molecular_kspace_count(tmp_path, force_binary, solver):
    compare(tmp_path, force_binary, lambda d: prepare_molecular(d, solver), ('charge',))
