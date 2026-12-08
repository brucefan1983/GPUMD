"""Exercise every classical/ILP force path changed by the atom-count refactor.

The offline P3 runner supplies the original baseline executable for a direct
per-atom comparison. In ordinary pytest runs these remain executable smoke
and nonzero-force tests; no reference executable or new model is required.
"""

import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from test_force_atom_count import execute, force_binary, snapshot
from test_force_neighbor_count import cluster_sizes

pytestmark = pytest.mark.fast
ROOT = Path(__file__).resolve().parents[1]
REGRESSION = ROOT / 'tests_regression/gpumd/fixtures'
FIELDS = {'energy_atom': 1, 'forces': 3, 'virial': 9, 'pos': 3}
TOLERANCES = {
    'energy_atom': dict(rtol=1e-5, atol=1e-8),
    'forces': dict(rtol=1e-4, atol=1e-6),
    'virial': dict(rtol=1e-4, atol=1e-6),
    'pos': dict(rtol=1e-8, atol=1e-7),
}
MOTIFS = {
    'Ar': [[0, 0, 0], [4.1, 0.1, 0], [1.9, 3.8, 0.6], [4.2, 4.1, 0.8]],
    'Si': [[0, 0, 0], [2.25, 0, 0], [0.625, 2, 0.5], [2.5, 2.125, 0.875]],
    'C': [[0, 0, 0], [1.47, 0, 0], [0.57, 1.28, 0.25], [1.9, 1.4, 0.5]],
    'Cu': [[0, 0, 0], [2.62, 0.12, 0], [1.2, 2.4, 0.5], [2.65, 2.5, 0.9]],
    'Ta': [[0, 0, 0], [2.88, 0.12, 0], [1.3, 2.65, 0.5], [2.9, 2.75, 0.9]],
}
CLASSICAL = {
    'lj': ('Ar', None),
    'sw': ('Si', 'potentials/sw/Si_Stillinger_1985.txt'),
    'eam_zhou': ('Cu', 'potentials/eam/Cu_Zhou_2004.txt'),
    'eam_dai': ('Cu', 'potentials/eam/Cu_Dai_2006.txt'),
    'eam_alloy': ('Cu', 'potentials/eam/CuNi.eam.alloy'),
    'adp': ('Ta', 'potentials/adp/Ta.adp.txt'),
    'tersoff_1988': ('C', None),
    'tersoff_1989': ('Si', 'potentials/tersoff/Si_Tersoff_1989.txt'),
    'tersoff_mini': ('Si', 'potentials/tersoff/Si_Fan_2019.txt'),
}
ILP = {
    'ilp_nep': (
        'bilayer_graphene_primitive.xyz', (14, 9, 1),
        [(REGRESSION / 'potentials/graphene_nep_ilp.txt', 'ilp_nep.txt'),
         (ROOT / 'potentials/hybrid_nep_ilp/bilayer_graphene_map_nep.txt', 'map.txt'),
         (ROOT / 'potentials/nep/C_2024_NEP4.txt', 'C_2024_NEP4.txt')],
        'potential ilp_nep.txt map.txt',
    ),
    'ilp_tersoff': (
        'bilayer_graphene_primitive.xyz', (14, 9, 1),
        [(REGRESSION / 'potentials/graphene_tersoff_ilp.txt', 'ilp_tersoff.txt'),
         (REGRESSION / 'potentials/graphene_tersoff_1988_params.txt', 'params.txt')],
        'potential ilp_tersoff.txt params.txt',
    ),
    'ilp_sw': (
        'bilayer_mos2_primitive.xyz', (13, 13, 1),
        [(ROOT / 'potentials/hybrid_sw_ilp/sw_ilp_mos2_ILP_oywg_2018.txt', 'sw_ilp.txt'),
         (ROOT / 'potentials/hybrid_sw_ilp/sw_ilp_mos2_SW_jjw_2018.txt', 'params.txt')],
        'potential sw_ilp.txt params.txt',
    ),
}


def write_model(directory, symbols, positions, cell, pbc, velocities, groups=None):
    lattice = ' '.join(f'{v:.17g}' for v in cell.ravel())
    properties = 'species:S:1:pos:R:3:vel:R:3'
    if groups is not None:
        properties += f':group:I:{groups.shape[1]}'
    with (directory / 'model.xyz').open('w') as stream:
        stream.write(f'{len(symbols)}\nLattice="{lattice}" pbc="{pbc}" '
                     f'Properties={properties}\n')
        for i, symbol in enumerate(symbols):
            row = [symbol, *(f'{x:.17g}' for x in positions[i]),
                   *(f'{x:.17g}' for x in velocities[i])]
            if groups is not None:
                row.extend(str(int(g)) for g in groups[i])
            stream.write(' '.join(row) + '\n')


def prepare_classical(directory, kind):
    symbol, model = CLASSICAL[kind]
    path = directory / 'potential.txt'
    if kind == 'lj':
        path.write_text('lj 1 Ar\n0.01 3.4 5.0\n')
    elif kind == 'tersoff_1988':
        params = (REGRESSION / 'potentials/graphene_tersoff_1988_params.txt').read_text()
        path.write_text('tersoff_1988 1 C\n' + params)
    else:
        shutil.copyfile(ROOT / model, path)
    # 257 atoms, all in interacting clusters: cross 64/128/256 thread boundaries.
    # Spacing also exceeds the longest cutoff plus skin, including through PBC.
    positions = []
    for i, size in enumerate(cluster_sizes(257)):
        origin = 4 + 14 * np.array([i % 6, i // 6 % 6, i // 36])
        positions.extend(origin + np.asarray(MOTIFS[symbol])[:size])
    symbols = [symbol] * len(positions)
    if kind == 'eam_alloy':
        symbols[1::2] = ['Ni'] * (len(symbols) // 2)
    velocities = np.random.default_rng(2026).uniform(-0.002, 0.002, (len(symbols), 3))
    write_model(directory, symbols, positions, np.diag([84., 84., 84.]),
                'T T T', velocities)
    return 'potential potential.txt', len(symbols)


def prepare_ilp(directory, kind, interleaved):
    filename, repeat, files, potential = ILP[kind]
    for src, name in files:
        shutil.copyfile(src, directory / name)
    lines = (REGRESSION / 'systems' / filename).read_text().splitlines()
    primitive = np.array(re.search(r'Lattice="([^"]+)"', lines[1]).group(1).split(),
                         dtype=float).reshape(3, 3)
    rows = [line.split() for line in lines[2:]]
    assert len(rows) == int(lines[0])
    symbols, positions, groups = [], [], []
    for index in np.ndindex(*repeat):
        shift = np.asarray(index) @ primitive
        for row in rows:
            symbols.append(row[0])
            positions.append(np.asarray(row[1:4], dtype=float) + shift)
            groups.append([int(g) for g in row[4:]])
    rng = np.random.default_rng(2026)
    cell = np.asarray(repeat)[:, None] * primitive
    positions = np.asarray(positions) + rng.uniform(-0.015, 0.015, (len(symbols), 3))
    # Keep every position inside the periodic x/y cell, retaining the nonperiodic z.
    frac = positions @ np.linalg.inv(cell)
    frac[:, :2] %= 1
    positions = frac @ cell
    groups = np.asarray(groups, dtype=int)
    velocities = rng.uniform(-0.002, 0.002, (len(symbols), 3))
    order = rng.permutation(len(symbols)) if interleaved else np.argsort(groups[:, 0], kind='stable')
    if interleaved:
        assert np.count_nonzero(np.diff(groups[order, 0])) > 2
    write_model(directory, np.asarray(symbols)[order], positions[order], cell,
                'T T F', velocities[order], groups[order])
    return potential, len(symbols)


def trajectory(directory, binary, prepare):
    directory.mkdir()
    potential, n = prepare(directory)
    execute(directory, binary, [
        potential, 'ensemble nve', 'time_step 0.1',
        'dump_xyz 1 trajectory.xyz precision double force potential virial', 'run 3',
    ])
    lines = (directory / 'trajectory.xyz').read_text().splitlines()
    assert len(lines) == 3 * (n + 2)
    frames = []
    for step in range(3):
        path = directory / f'frame_{step}.xyz'
        path.write_text('\n'.join(lines[step*(n+2):(step+1)*(n+2)]) + '\n')
        _, data = snapshot(path, n)
        for name, width in FIELDS.items():
            assert data[name].shape == (n, width), name
        assert np.linalg.norm(data['forces'][-1]) > 1e-4
        assert np.max(np.abs(data['energy_atom'])) > 1e-4
        assert np.max(np.abs(data['virial'])) > 1e-4
        frames.append(data)
    assert np.max(np.abs(frames[-1]['pos'] - frames[0]['pos'])) > 1e-6
    return frames


def compare_paths(tmp_path, binary, prepare):
    baseline = os.environ.get('GPUMD_P3_BASELINE')
    if baseline:
        reference = trajectory(tmp_path / 'baseline', Path(baseline).resolve(), prepare)
    actual = trajectory(tmp_path / 'candidate', binary, prepare)
    if baseline:
        for step, (expected, observed) in enumerate(zip(reference, actual), start=1):
            for name in FIELDS:
                np.testing.assert_allclose(observed[name], expected[name],
                                           **TOLERANCES[name], err_msg=f'step {step}: {name}')


@pytest.mark.parametrize('kind', CLASSICAL)
def test_classical_force_trajectory(tmp_path, force_binary, kind):
    compare_paths(tmp_path, force_binary, lambda directory: prepare_classical(directory, kind))


@pytest.mark.parametrize('kind', ILP)
@pytest.mark.parametrize('interleaved', [False, True], ids=['layers', 'interleaved'])
def test_ilp_force_trajectory(tmp_path, force_binary, kind, interleaved):
    compare_paths(tmp_path, force_binary,
                  lambda directory: prepare_ilp(directory, kind, interleaved))
