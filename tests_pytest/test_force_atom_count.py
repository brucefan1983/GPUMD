"""Exercise the atom-count contract through the ordinary GPUMD executable.

The LJ oracle is independent of GPUMD and does not need a trained model.
In particular, replicate changes the atom count before the GPU arrays exist,
and SD minimization evaluates a separate trial position and force array.
"""

import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.fast
EPSILON = 0.01
SIGMA = 3.4
CUTOFF = 5.0


@pytest.fixture
def force_binary(gpumd_command):
    # The offline P1 runner executes the same tests with each binary.
    binary = Path(os.environ.get('GPUMD_ATOM_COUNT_BINARY', gpumd_command)).resolve()
    assert binary.is_file(), f'GPUMD executable not found: {binary}'
    return binary


def prepare(directory, distance=4.4):
    (directory / 'lj.txt').write_text(f'lj 1 Ar\n{EPSILON} {SIGMA} {CUTOFF}\n')
    (directory / 'model.xyz').write_text(
        '2\nLattice="18 0 0 0 18 0 0 0 18" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n'
        f'Ar 3 3 3 0 0 0\nAr {3 + distance:.17g} 3 3 0 0 0\n'
    )


def execute(directory, binary, commands):
    (directory / 'run.in').write_text('\n'.join(commands) + '\n')
    completed = subprocess.run(
        [str(binary)], cwd=directory, text=True, capture_output=True, timeout=120
    )
    (directory / 'run.log').write_text(completed.stdout + completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def snapshot(path, expected_atoms):
    # Read a single extended-XYZ frame without ASE remapping GPUMD's atom fields.
    lines = path.read_text().splitlines()
    n = int(lines[0])
    assert n == expected_atoms
    assert len(lines) == n + 2
    properties = re.search(r'(?:^|\s)Properties=([^\s]+)', lines[1])
    assert properties is not None, lines[1]
    fields = properties.group(1).strip('"').split(':')
    assert len(fields) % 3 == 0
    rows = [line.split() for line in lines[2:]]
    data = {}
    start = 0
    for name, kind, size in zip(fields[::3], fields[1::3], fields[2::3]):
        width = int(size)
        if kind == 'R':
            value = np.asarray([row[start:start + width] for row in rows], dtype=float)
            assert value.shape == (n, width) and np.isfinite(value).all(), name
            data[name] = value
        start += width
    assert all(len(row) == start for row in rows)
    lattice = re.search(r'(?:^|\s)Lattice="([^"]+)"', lines[1])
    assert lattice is not None, lines[1]
    cell = np.asarray(lattice.group(1).split(), dtype=float).reshape(3, 3)
    return cell, data


def lj_reference(cell, positions):
    # All fixtures in this test are orthogonal; replicate changes the box.
    lengths = np.diag(cell)
    np.testing.assert_array_equal(cell, np.diag(lengths))
    count = len(positions)
    energy = np.zeros(count)
    force = np.zeros((count, 3))
    virial_xx = np.zeros(count)
    for i in range(count):
        for j in range(i + 1, count):
            dr = positions[j] - positions[i]
            dr -= lengths * np.rint(dr / lengths)
            r2 = np.dot(dr, dr)
            if r2 >= CUTOFF**2:
                continue
            assert r2 > 0
            s6 = (SIGMA**2 / r2)**3
            e = 4 * EPSILON * (s6**2 - s6)
            f = 24 * EPSILON * (s6 - 2 * s6**2) / r2 * dr
            energy[[i, j]] += 0.5 * e
            force[i] += f
            force[j] -= f
            virial_xx[[i, j]] -= 0.5 * dr[0] * f[0]
    return energy, force, virial_xx


def check_lj_snapshot(directory, expected_atoms):
    cell, data = snapshot(directory / 'snapshot.xyz', expected_atoms)
    energy, force, virial_xx = lj_reference(cell, data['pos'])
    np.testing.assert_allclose(data['energy_atom'][:, 0], energy, rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(data['forces'], force, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(data['virial'][:, 0], virial_xx, rtol=2e-5, atol=2e-7)
    # The pairs are aligned with x; all other virial components vanish.
    np.testing.assert_allclose(data['virial'][:, 1:], 0, atol=2e-7)
    return data


@pytest.mark.parametrize('replicate', [(1, 1, 1), (3, 2, 1)])
def test_atom_count_after_replicate(tmp_path, force_binary, replicate):
    prepare(tmp_path)
    execute(tmp_path, force_binary, [
        'replicate ' + ' '.join(map(str, replicate)),
        'potential lj.txt',
        'ensemble nve',
        'time_step 0',
        'dump_xyz 1 snapshot.xyz precision double force potential virial',
        'run 1',
    ])
    data = check_lj_snapshot(tmp_path, 2 * int(np.prod(replicate)))
    assert np.all(np.abs(data['forces'][:, 0]) > 1e-4)


@pytest.mark.parametrize('method', ['sd', 'fire'])
def test_minimizer_trial_arrays(tmp_path, force_binary, method):
    prepare(tmp_path)
    execute(tmp_path, force_binary, [
        'potential lj.txt',
        f'minimize {method} 1e-8 5',
        'ensemble nve',
        'time_step 0',
        'dump_xyz 1 snapshot.xyz precision double force potential virial',
        'run 1',
    ])
    check_lj_snapshot(tmp_path, 2)


def test_pimd_uses_one_physical_atom_count_per_bead(tmp_path, force_binary):
    prepare(tmp_path)
    execute(tmp_path, force_binary, [
        'replicate 2 1 1',
        'potential lj.txt',
        'velocity 300 seed 42',
        'ensemble pimd 4 300 300 100',
        'time_step 0.1',
        'dump_beads 1 0 1',
        'run 1',
    ])
    paths = sorted(tmp_path.glob('beads_dump_*.xyz'))
    assert [path.name for path in paths] == [f'beads_dump_{i}.xyz' for i in range(4)]
    for path in paths:
        _, data = snapshot(path, 4)
        force = data['forces']
        assert force.shape == (4, 3)
        # Every atom, including the last one, must receive a force.
        assert np.all(np.linalg.norm(force, axis=1) > 1e-6)
