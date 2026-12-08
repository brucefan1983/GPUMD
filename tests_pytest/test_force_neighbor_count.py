"""Full-system neighbor and many-body force coverage at GPU block boundaries.

Use disconnected, non-collinear clusters to compare each atom against the same
cluster evaluated independently. The SW and NEP paths exercise the double and
float partial-force reductions, respectively. A moving LJ pair has an analytic
oracle and crosses the buffered-neighbor and true force cutoffs.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from test_force_atom_count import (
    CUTOFF,
    EPSILON,
    SIGMA,
    execute,
    force_binary,
    lj_reference,
    snapshot,
)

pytestmark = pytest.mark.fast
ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'sw': (
        'Si', ROOT / 'potentials/sw/Si_Stillinger_1985.txt',
        np.array([[0, 0, 0], [2.25, 0, 0], [0.625, 2, 0.5], [2.5, 2.125, 0.875]]),
    ),
    'nep': (
        'C', ROOT / 'tests_pytest/fixtures/models/nep_C.txt',
        np.array([[0, 0, 0], [1.5, 0, 0], [0.5, 1.375, 0.25], [1.625, 1.75, 0.5]]),
    ),
}
SIZES = [63, 64, 65, 127, 128, 129, 255, 256, 257]


def cluster_sizes(n):
    """Partition n into clusters of 2, 3 or 4 atoms (no isolated tail atom)."""
    count, remainder = divmod(n, 3)
    sizes = [3] * count
    if remainder == 1:
        sizes[-1] = 4
    elif remainder == 2:
        sizes.append(2)
    assert sum(sizes) == n
    return sizes


def write_clusters(directory, kind, sizes, tilted):
    symbol, model, motif = MODELS[kind]
    shutil.copyfile(model, directory / 'potential.txt')
    positions = []
    # The nearest distinct clusters are separated by more than either model's
    # radial cutoff plus the skin, including across periodic boundaries.
    for i, size in enumerate(sizes):
        origin = 4 + 12 * np.array([i % 6, (i // 6) % 6, i // 36])
        positions.extend(origin + motif[:size])
    lattice = '72 0 0 4 72 0 0 0 72' if tilted else '72 0 0 0 72 0 0 0 72'
    pbc = 'T T F' if tilted else 'T T T'
    with (directory / 'model.xyz').open('w') as stream:
        stream.write(f'{len(positions)}\nLattice="{lattice}" pbc="{pbc}" '
                     'Properties=species:S:1:pos:R:3:vel:R:3\n')
        for x, y, z in positions:
            stream.write(f'{symbol} {x:.17g} {y:.17g} {z:.17g} 0 0 0\n')


def evaluate_clusters(directory, binary, kind, sizes, tilted):
    directory.mkdir()
    write_clusters(directory, kind, sizes, tilted)
    execute(directory, binary, [
        'potential potential.txt',
        'ensemble nve',
        'time_step 0',
        'dump_xyz 1 snapshot.xyz precision double force potential virial',
        'run 1',
    ])
    _, data = snapshot(directory / 'snapshot.xyz', sum(sizes))
    return data


@pytest.mark.parametrize('kind,n,tilted', [
    *[('sw', n, False) for n in SIZES],
    *[('nep', n, False) for n in (63, 64, 65)],
    ('sw', 129, True),
    ('nep', 257, True),
])
def test_full_system_force_at_block_boundary(tmp_path, force_binary, kind, n, tilted):
    sizes = cluster_sizes(n)
    references = {
        size: evaluate_clusters(tmp_path / f'reference_{size}', force_binary,
                                kind, [size], tilted)
        for size in sorted(set(sizes))
    }
    actual = evaluate_clusters(tmp_path / 'full', force_binary, kind, sizes, tilted)
    for name in ('energy_atom', 'forces', 'virial'):
        expected = np.concatenate([references[size][name] for size in sizes], axis=0)
        # Translation/permutation tolerances used for GPU NEP force checks also
        # cover the FP32 partial-force reduction. SW uses double partial forces.
        tol = dict(rtol=1e-4, atol=3e-5) if kind == 'nep' else dict(rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(actual[name], expected, **tol, err_msg=name)
    # A missing last atom must not pass because its reference force was zero.
    assert np.linalg.norm(references[sizes[-1]]['forces'][-1]) > 1e-4
    assert np.linalg.norm(actual['forces'][-1]) > 1e-4


def test_neighbor_rebuild_when_pair_enters_cutoff(tmp_path, force_binary):
    (tmp_path / 'lj.txt').write_text(f'lj 1 Ar\n{EPSILON} {SIGMA} {CUTOFF}\n')
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="18 0 0 0 18 0 0 0 18" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n'
        'Ar 3 3 3 0.4 0 0\nAr 10 3 3 -0.4 0 0\n'
    )
    execute(tmp_path, force_binary, [
        'potential lj.txt',
        'ensemble nve',
        'time_step 1',
        'dump_xyz 1 trajectory.xyz precision double force potential virial',
        'run 4',
    ])
    lines = (tmp_path / 'trajectory.xyz').read_text().splitlines()
    assert len(lines) == 16
    distances = []
    forces = []
    for i in range(4):
        path = tmp_path / f'frame_{i}.xyz'
        path.write_text('\n'.join(lines[4*i:4*i+4]) + '\n')
        cell, data = snapshot(path, 2)
        energy, force, virial_xx = lj_reference(cell, data['pos'])
        np.testing.assert_allclose(data['energy_atom'][:, 0], energy, rtol=2e-5, atol=1e-8)
        np.testing.assert_allclose(data['forces'], force, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(data['virial'][:, 0], virial_xx, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(data['virial'][:, 1:], 0, atol=2e-7)
        distances.append(np.linalg.norm(data['pos'][1] - data['pos'][0]))
        forces.append(np.linalg.norm(data['forces'][1]))
    assert distances[0] > CUTOFF + 1.0
    assert distances[-1] < CUTOFF
    assert forces[0] == 0.0
    assert forces[-1] > 1e-4
