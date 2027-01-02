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


def _gpumd_predictions(tmp_path, gpumd_command, copies=1):
    (tmp_path / 'run.in').write_text(
        f'replicate {copies} 1 1\npotential nep.txt\nvelocity 1\nensemble nve\ntime_step 0\n'
        'dump_xyz 1 dump.xyz force precision double\nrun 1\n'
    )
    subprocess.run([gpumd_command], cwd=tmp_path, check=True)
    dump = tmp_path / 'dump.xyz'
    header = dump.read_text().splitlines()[1]
    energy = float(re.search(r'energy=(\S+)', header)[1])
    virial = np.fromstring(re.search(r'virial="([^"]+)"', header)[1], sep=' ')
    forces = np.loadtxt(dump, skiprows=2, usecols=(4, 5, 6))
    return energy, forces, virial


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
    # Multi-GPU NEP needs five cutoffs per GPU along the partition direction.
    copies = 4
    md_energy, md_forces, _ = _gpumd_predictions(tmp_path, gpumd_command, copies)
    assert abs(md_energy / (copies * atoms) - energy[0]) < 1e-5
    np.testing.assert_allclose(
        md_forces, np.tile(forces[:atoms], (copies, 1)), atol=1e-4, rtol=0, equal_nan=False
    )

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


@pytest.mark.parametrize('mode', ['universal', 'typewise', 'flexible'])
def test_gnep_zbl_pairs(tmp_path, gnep, gpumd_command, mode):
    """Isolate nonzero ZBL forces and the switching function with a zero network."""
    settings = (
        'type 2 C Si\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        'zbl 2\nbatch 2\nepoch 10\nstart_lr 0\nstop_lr 0\nseed 42\n'
    )
    screening = [0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162]
    # Pair order in zbl.in is C-C, C-Si, Si-Si.
    pairs = [[1, 2, *screening]] * 3
    if mode == 'typewise':
        settings += 'use_typewise_cutoff_zbl 0.75\n'
        pairs = [[0, min(2, 0.75 * r), *screening] for r in (2, 1 + 1.38667, 2 * 1.38667)]
    elif mode == 'flexible':
        pairs = [
            [0.75, 1.5, 0.2, 3, 0.5, 0.95, 0.25, 0.42, 0.05, 0.21],
            [1, 1.875, 0.1, 3.1, 0.6, 0.9, 0.27, 0.4, 0.03, 0.2],
            [1.25, 2, 0.3, 3.2, 0.4, 1, 0.26, 0.45, 0.04, 0.19],
        ]
        np.savetxt(tmp_path / 'zbl.in', pairs)

    # Separate dimers so the per-atom forces check each pair independently.
    dimers = [(0, 0, [0.875, 0, 0]), (1, 0, [1, 0.5, -0.25]), (1, 1, [1.5, -0.5, 0.5])]
    dimers.extend((0, 1, [r, 0, 0]) for r in (1, 1.75, 1.875, 2, 2.125))
    atoms = 2 * len(dimers)
    xyz = (
        f'{atoms}\nLattice="48 0 0 0 16 0 0 0 16" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=0 virial="0 0 0 0 0 0 0 0 0"\n'
    )
    energy = 0.0
    forces = np.zeros((atoms, 3))
    virial = np.zeros((3, 3))
    for i, (a, b, dr) in enumerate(dimers):
        origin = np.array([2 + 6 * i, 4, 4])
        for species, (x, y, z) in [(a, origin), (b, origin + dr)]:
            xyz += f'{"Si" if species else "C"} {x} {y} {z} 0 0 0\n'
        inner, outer, *coeff = pairs[a + b]
        r = np.linalg.norm(dr)
        if r >= outer:
            continue
        # Complex-step differentiation of the screened pair energy.
        t = r + 1e-20j
        za, zb = (6, 14)[a], (6, 14)[b]
        u = t * 2.134563 * (za**0.23 + zb**0.23)
        phi = sum(c * np.exp(-d * u) for c, d in zip(coeff[::2], coeff[1::2]))
        switch = 1 if r < inner else (1 + np.cos(np.pi * (t - inner) / (outer - inner))) / 2
        pair = 14.399645 * za * zb * phi * switch / t
        energy += pair.real
        forces[2 * i] = pair.imag / 1e-20 * np.asarray(dr) / r
        forces[2 * i + 1] = -forces[2 * i]
        virial += np.outer(dr, forces[2 * i + 1])

    # Reverse the atom order in the second shard.
    lines = xyz.splitlines(keepends=True)
    (tmp_path / 'model.xyz').write_text(xyz)
    (tmp_path / 'train.xyz').write_text(xyz + ''.join(lines[:2] + lines[:1:-1]))
    (tmp_path / 'gnep.in').write_text(settings)
    np.savetxt(tmp_path / 'gnep.restart', np.zeros(20))
    subprocess.run([gnep], cwd=tmp_path, check=True)
    expected = virial[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
    for name, ref in [
        ('energy', np.full((2, 1), energy / atoms)),
        ('force', np.vstack((forces, forces[::-1]))),
        ('virial', np.tile(expected / atoms, (2, 1))),
    ]:
        prediction, _ = np.hsplit(np.loadtxt(tmp_path / f'{name}_train.out'), 2)
        np.testing.assert_allclose(prediction, ref, atol=1e-6, rtol=5e-5)

    md_energy, md_force, md_virial = _gpumd_predictions(tmp_path, gpumd_command)
    np.testing.assert_allclose(md_energy, energy, atol=1e-6, rtol=5e-5)
    np.testing.assert_allclose(md_force, forces, atol=1e-6, rtol=5e-5)
    np.testing.assert_allclose(md_virial, virial.ravel(), atol=1e-6, rtol=5e-5)


def _write_flexible_zbl(tmp_path, elements, cutoff, radii):
    """One C-Si dimer, a minimal network and zbl.in with the given inner and outer cutoffs."""
    for name in ('train.xyz', 'model.xyz'):
        (tmp_path / name).write_text(
            '2\nLattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:forces:R:3 '
            'energy=0\nC 10 10 10 0 0 0\nSi 12 10 10 0 0 0\n'
        )
    (tmp_path / 'gnep.in').write_text(
        f'type {len(elements)} {" ".join(elements)}\ncutoff {cutoff}\nn_max 0 0\nbasis_size 0 0\n'
        'l_max 2\nneuron 1\nzbl 2\nbatch 1\nepoch 1\nseed 42\n'
    )
    screening = [0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162]
    np.savetxt(tmp_path / 'zbl.in', [[*pair, *screening] for pair in radii])


@pytest.mark.parametrize('mixed, error', [
    ((1, 3.5), None),
    ((1, 3.51), 'The outer ZBL cutoff for C-Si must not exceed the angular cutoff.'),
    ((2, 2), 'The cutoffs for C-Si in zbl.in must satisfy 0 <= inner < outer.'),
])
def test_gnep_flexible_zbl_cutoffs(tmp_path, gnep, gpumd_command, mixed, error):
    """ZBL uses the angular neighbors, so its pair cutoffs must end within the angular ones."""
    _write_flexible_zbl(tmp_path, ['C', 'Si'], '5 3 5 4', [(1, 3), mixed, (1, 4)])
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True)
    log = result.stdout + result.stderr
    if error:
        assert result.returncode == 1 and error in result.stderr, log
        assert not (tmp_path / 'nep.txt').exists()
    else:
        assert result.returncode == 0, log
        _gpumd_predictions(tmp_path, gpumd_command)


@pytest.mark.parametrize('count', [10, 11])
def test_gnep_flexible_zbl_type_limit(tmp_path, gnep, count):
    elements = 'C Si Ge Sn Pb Cu Ag Au Ni Pd Pt'.split()[:count]
    _write_flexible_zbl(tmp_path, elements, '5 3', [(1, 3)] * (count * (count + 1) // 2))
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True)
    log = result.stdout + result.stderr
    if count > 10:
        assert result.returncode == 1, log
        assert 'Flexible ZBL supports at most 10 atom types.' in result.stderr, log
    else:
        assert result.returncode == 0 and (tmp_path / 'nep.txt').exists(), log


def test_gnep_neighbor_tiles(tmp_path, gnep):
    """Dimers span block boundaries, with an isolated atom before each odd-sized group."""
    sizes = np.array([1, 255, 256, 257, 513])
    frames = []
    expected = []
    # At r = 2, the cutoff is 1/2. A dimer has q_l = (2l+1) cutoff^2 / (4 pi).
    angular = (3 + 5) / (4 * np.pi)
    energy = np.tanh(0.5 + 0.25 * angular)
    force = (np.pi / 4) * (1 + angular) * (1 - energy**2)
    for atoms in sizes:
        frames.append(
            f'{atoms}\nLattice="64 0 0 0 64 0 0 0 64" Properties=species:S:1:pos:R:3:forces:R:3 '
            'energy=0 virial="0 0 0 0 0 0 0 0 0"\n'
        )
        if atoms % 2:
            frames.append('Ge 62 62 62 0 0 0\n')
            expected.append((0, 0, 0))
        for i in range(atoms // 2):
            x, y, z = 2 + 8 * (i % 8), 2 + 8 * (i // 8 % 8), 2 + 8 * (i // 64)
            frames.append(f'Ge {x} {y} {z} 0 0 0\nGe {x + 2} {y} {z} 0 0 0\n')
            expected.extend([(-force, 0, 0), (force, 0, 0)])
    (tmp_path / 'train.xyz').write_text(''.join(frames))
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\nbatch 5\nprediction 1\n'
    )
    (tmp_path / 'nep.txt').write_text(
        'nep 1 Ge\nformat_version 1\nmodel nep\ncutoff 4 4 1 1\n'
        'n_max 0 0\nbasis_size 0 0\nl_max 2 0 0\nann 1 0\nenergy_reference 0\n'
        '@ parameters 8\n1\n1\n1\n0\n1\n0\n1\n1\n@ q_scaler 3\n1\n1\n1\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True, timeout=90)
    fraction = 2 * (sizes // 2) / sizes
    virial = np.zeros((len(sizes), 6))
    virial[:, 0] = fraction * force
    for name, ref in [('energy', fraction[:, None] * energy), ('force', expected), ('virial', virial)]:
        prediction, _ = np.hsplit(np.loadtxt(tmp_path / f'{name}_train.out'), 2)
        np.testing.assert_allclose(prediction, ref, atol=1e-6, rtol=5e-5, equal_nan=False)


def test_gnep_force_cancellation(tmp_path, gnep):
    """Inversion symmetry cancels every force contribution at the central atom."""
    positions = np.indices((5, 5, 5)).reshape(3, -1).T + 6
    (tmp_path / 'train.xyz').write_text(
        f'{len(positions)}\nLattice="16 0 0 0 16 0 0 0 16" '
        'Properties=species:S:1:pos:R:3:forces:R:3 energy=0\n'
        + ''.join(f'Ge {x} {y} {z} 0 0 0\n' for x, y, z in positions)
    )
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\nprediction 1\n'
    )
    # A radial neuron in the linear region of tanh gives equal and opposite
    # contributions without relying on the summation order of its descriptors.
    (tmp_path / 'nep.txt').write_text(
        'nep 1 Ge\nformat_version 1\nmodel nep\ncutoff 4 4 124 124\n'
        'n_max 0 0\nbasis_size 0 0\nl_max 2 0 0\nann 1 0\nenergy_reference 0\n'
        '@ parameters 8\n9.5367431640625e-7\n0\n0\n0\n16777216\n0\n1\n1\n'
        '@ q_scaler 3\n1\n1\n1\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True)
    forces = np.loadtxt(tmp_path / 'force_train.out')[:, :3]
    assert forces.shape == positions.shape and np.isfinite(forces).all()
    assert np.linalg.norm(forces[0]) > 1
    np.testing.assert_allclose(forces[len(positions) // 2], 0, atol=1e-6, rtol=0)


@pytest.mark.parametrize('order', [2, 4, 8])
def test_gnep_mixed_gradient(tmp_path, gnep, order):
    """Check a complete Adam step and, in diagnostic builds, every gradient."""
    positions = np.array([[1., 1., 1.], [2.5, 1.2, 1.3], [1.4, 3., 2.]])
    (tmp_path / 'train.xyz').write_text(
        '3\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-1 virial="1 2 3 2 4 5 3 5 6"\n'
        + ''.join(f'Ge {x} {y} {z} 0 0 0\n' for x, y, z in positions)
    )
    (tmp_path / 'gnep.in').write_text(
        f'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max {order}\nneuron 1\n'
        'lambda_shear 2\nbatch 1\nepoch 1\nstop_lr 0.001\nseed 42\n'
    )
    angular = [-0.3, 0.2, 0.15, -0.1, -0.04, 0.03, 0.02, -0.01]
    initial = np.array([0.4, *angular[:order], 0.1, 0.7, 0.2, 0.8, -0.6])
    restart = tmp_path / 'gnep.restart'
    np.savetxt(restart, initial)
    subprocess.run([gnep], cwd=tmp_path, check=True)
    scales = np.array((tmp_path / 'nep.txt').read_text().splitlines()[-(order + 1):], float)

    def energy(r, params):
        wr, *weights, b, w, bias, cr, ca = params
        dr = r[:, None] - r[None, :]
        distance = np.sqrt((dr ** 2).sum(axis=2) + np.eye(3))
        cutoff = (1 + np.cos(np.pi * distance / 4)) / 2
        np.fill_diagonal(cutoff, 0)
        radial = cr * cutoff.sum(axis=1)
        # Evaluate the angular invariants independently via the addition theorem.
        unit = dr / distance[:, :, None]
        cosine = unit @ unit.transpose(0, 2, 1)
        pairs = ca ** 2 * cutoff[:, :, None] * cutoff[:, None, :] / (4 * np.pi)
        legendre = np.polynomial.legendre.legvander(cosine, order)
        z = wr * scales[0] * radial - b
        for degree, weight in enumerate(weights, 1):
            q = (2 * degree + 1) * (pairs * legendre[..., degree]).sum(axis=(1, 2))
            z += weight * scales[degree] * q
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


@pytest.mark.parametrize('shift', ['', 'energy_shift 1\n'])
def test_gnep_isolated_atom(tmp_path, gnep, shift):
    """With no neighbours only the hidden bias, output weight and type bias can learn."""
    (tmp_path / 'train.xyz').write_text(
        '1\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-0.25\nGe 10 10 10 0 0 0\n'
    )
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        'batch 1\nepoch 1\nstop_lr 0.001\nseed 42\n' + shift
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


@pytest.mark.parametrize('counts,energies,weights', [
    ([[1]], [-2], [1]),
    ([[1], [3]], [2, -6], [2, 1]),
    ([[2, 0], [0, 1], [1, 2]], [-6, 2, 1], [1, 1, 1]),
    ([[1, 1], [0, 2], [3, 1], [1, 0], [2, 1]], [2, 4, -4, -3, 1], [1, 2, 1, 3, 1]),
    ([[1, 2, 0], [2, 4, 0]], [-5, -10], [1, 1]),
])
def test_gnep_energy_shift(tmp_path, gnep, counts, energies, weights):
    """Freeze Adam to isolate the signed energy offset from subsequent updates."""
    counts = np.array(counts)
    elements = ['Ge', 'Sb', 'Te'][:counts.shape[1]]
    frames = []
    for row, energy, weight in zip(counts, energies, weights):
        frames.append(
            f'{sum(row)}\nLattice="20 0 0 0 20 0 0 0 20" '
            f'Properties=species:S:1:pos:R:3:forces:R:3 energy={energy} weight={weight} '
            'virial="0 0 0 0 0 0 0 0 0"\n'
        )
        for i, symbol in enumerate(np.repeat(elements, row)):
            frames.append(f'{symbol} {1 + 1.5 * i} 1 1 0 0 0\n')
    for name in ('train.xyz', 'test.xyz'):
        (tmp_path / name).write_text(''.join(frames))

    def frozen(batch, shift):
        (tmp_path / 'gnep.in').write_text(
            f"type {len(elements)} {' '.join(elements)}\n"
            'cutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 2\n'
            f'batch {batch}\nepoch 1\nstart_lr 0\nstop_lr 0\nseed 42\nenergy_shift {shift}\n'
        )
        subprocess.run([gnep], cwd=tmp_path, check=True)
        (tmp_path / 'gnep.restart').unlink()
        model = (tmp_path / 'nep.txt').read_text()
        refs = np.fromstring(re.search(r'energy_reference (.*)', model)[1], sep=' ')
        energy = np.loadtxt(tmp_path / 'energy_test.out', ndmin=2)[:, 0]
        derivatives = [(tmp_path / f'{k}_test.out').read_bytes() for k in ('force', 'virial')]
        return refs, energy, derivatives

    fractions = counts / counts.sum(axis=1, keepdims=True)
    target = energies / counts.sum(axis=1)
    expected = np.linalg.lstsq(
        fractions * np.array(weights)[:, None], target * weights, rcond=None
    )[0]
    base, energy0, derivatives0 = frozen(len(counts), 0)
    for batch in sorted({1, min(2, len(counts)), len(counts)}):
        refs, energy, derivatives = frozen(batch, 1)
        np.testing.assert_allclose(refs - base, expected, atol=3e-7, rtol=0)
        np.testing.assert_allclose(energy - energy0, fractions @ expected, atol=1e-5, rtol=0)
        assert derivatives == derivatives0


def test_gnep_global_training_errors(tmp_path, gnep):
    """A zero model isolates global weighted RMSE from Adam and force accumulation."""
    # Two GPUs split these frames as [1, 2, 5] and [3, 4]. Rounding shard means
    # separately changes the last printed digit of both energy and virial.
    atoms = np.arange(1, 6)
    weights = np.array([1, 2, 0.5, 1, 0.25])
    energy = np.array([2449, 5813, 4836, 3678, 3252]) / 1024
    virial = np.array([0, 719, 7358, 934, 4788]) / 1024
    frames = []
    for n, w, e, v in zip(atoms, weights, energy, virial):
        label = f' virial="{n * v} 0 0 0 0 0 0 0 0"' if n > 1 else ''
        frames.append(
            f'{n}\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={n * e} weight={w}{label}\n'
        )
        frames.extend(f'Ge {1 + 2 * i} 1 1 1 0 0\n' for i in range(n))
    for name in ('train.xyz', 'test.xyz'):
        (tmp_path / name).write_text(''.join(frames))
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        'batch 5\nepoch 1\nstart_lr 0\nstop_lr 0\nseed 42\n'
    )
    np.savetxt(tmp_path / 'gnep.restart', np.zeros(8))
    subprocess.run([gnep], cwd=tmp_path, check=True)
    row = (tmp_path / 'loss.out').read_text().split()
    for start, weight in [(2, weights), (5, np.ones_like(weights))]:
        expected = [
            np.sqrt(np.mean((energy * weight) ** 2)),
            np.sqrt(np.dot(atoms, weight ** 2) / (3 * atoms.sum())),
            np.linalg.norm(virial[1:] * weight[1:]) / np.sqrt(6 * (len(atoms) - 1)),
        ]
        assert row[start:start + 3] == [f'{x:.5f}' for x in expected]


@pytest.mark.parametrize('batch', [1, 2])
def test_gnep_clipped_adam(tmp_path, gnep, batch):
    """Only the type bias learns. Batch two alternates a pair and a singleton each epoch."""
    frame = (
        '1\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-0.006\nGe 10 10 10 0 0 0\n'
    )
    (tmp_path / 'train.xyz').write_text(frame * 3)
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 4 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        f'seed 42\nlambda_e 100\nbatch {batch}\nepoch 7\nstart_lr 0.02\nstop_lr 0.02\n'
    )
    restart = tmp_path / 'gnep.restart'
    expected = np.zeros(8)
    np.savetxt(restart, expected)
    subprocess.run([gnep], cwd=tmp_path, check=True)

    mean = variance = 0.0
    for step in range(1, 7 * ((3 + batch - 1) // batch) + 1):
        gradient = 200 * (expected[5] - 0.006)
        norm = abs(gradient)
        average = norm if step == 1 else 0.9 * average + 0.1 * norm
        gradient = np.clip(gradient, -average, average)
        mean = 0.9 * mean + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * gradient**2
        update = (mean / (1 - 0.9**step)) / (np.sqrt(variance / (1 - 0.999**step)) + 1e-8)
        expected[5] -= 0.02 * update
    np.testing.assert_allclose(np.loadtxt(restart), expected, atol=1e-6, rtol=5e-5, equal_nan=False)


@pytest.mark.parametrize('epochs', [10, 20])
def test_gnep_repeated_shards(tmp_path, gnep, epochs):
    """Revisit uneven batches and compare cached training geometry with fresh prediction."""
    frames = []
    for i in range(9):
        atoms = 1 + i % 4
        virial = ' virial="1 0 0 0 1 0 0 0 1"' if i % 2 else ''
        frames.append(
            f'{atoms}\nLattice="30 0 0 0 30 0 0 0 30" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={i - 9}{virial}\n'
            + ''.join(f'Ge {2 + j * (2 + i / 20)} 1 1 {i / 10} 0 0\n' for j in range(atoms))
        )
    settings = 'type 1 Ge\ncutoff 6 4\nn_max 1 1\nbasis_size 1 1\nl_max 2\nneuron 3\nseed 42\n'
    (tmp_path / 'train.xyz').write_text(''.join(frames))
    (tmp_path / 'gnep.in').write_text(settings + f'batch 5\nepoch {epochs}\nenergy_shift 1\n')
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True, check=True, timeout=90)
    devices = int(re.search(r'number of GPUs = (\d+)', result.stdout)[1])
    plan = re.findall(r'active_gpus=(\d+) configurations=(\d+)', result.stdout)
    assert len(plan) == 2 * epochs
    for i in range(0, len(plan), 2):
        assert sorted((int(g), int(c)) for g, c in plan[i:i + 2]) == [(min(devices, c), c) for c in (4, 5)]
    files = [tmp_path / f'{field}_train.out' for field in ('energy', 'force', 'virial', 'stress')]
    trained = [np.loadtxt(f) for f in files]
    (tmp_path / 'train.xyz').write_text(''.join(frames[::2] + frames[1::2]))
    (tmp_path / 'gnep.in').write_text(settings + 'prediction 1\nbatch 9\n')
    subprocess.run([gnep], cwd=tmp_path, check=True, timeout=90)
    for f, expected in zip(files, trained):
        np.testing.assert_allclose(np.loadtxt(f), expected, rtol=5e-5, atol=1e-6, equal_nan=False)


@pytest.mark.parametrize(('angular_order', 'n_max'), [(2, '3 2'), (4, '12 0'), (8, '3 2')])
def test_gnep_neighbor_groups(tmp_path, gnep, angular_order, n_max):
    """Cached training pairs and fresh test pairs must agree at fixed parameters."""
    frames = []
    for atoms in (1, 3, 33, 5, 2):
        frames.append(
            f'{atoms}\nLattice="19 0 0 0 19 0 0 0 19" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={-atoms} virial="1 2 3 2 -4 5 3 5 6"\n'
            + ''.join(
                f'Ge {1.7 * (i % 4)} {1.8 * (i // 4 % 3)} {1.9 * (i // 12)} 0 0 0\n'
                for i in range(atoms)
            )
        )
    for name in ('train.xyz', 'test.xyz'):
        (tmp_path / name).write_text(''.join(frames))
    (tmp_path / 'gnep.in').write_text(
        f'type 1 Ge\ncutoff 6 4\nn_max {n_max}\nbasis_size 5 3\nneuron 7\n'
        f'l_max {angular_order}\nbatch 5\nepoch 2\nstart_lr 0\nstop_lr 0\nseed 42\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True, timeout=90)
    loss = np.loadtxt(tmp_path / 'loss.out')
    assert np.isfinite(loss).all() and (loss[:, 2:5] > 0).all()
    np.testing.assert_array_equal(loss[:, 2:5], loss[:, 5:8])
    np.testing.assert_array_equal(loss[0, 2:5], loss[1, 2:5])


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


@pytest.mark.parametrize(
    'setting, epochs, batch',
    [('', 10, 4), ('lr_schedule cosine', 10, 2), ('lr_schedule shoulder', 10, 4),
     ('lr_schedule shoulder', 12, 2), ('lr_schedule shoulder', 1, 2),
     ('lr_cos_restart 1 1 3 2 1', 7, 4)],
)
def test_gnep_learning_rate(tmp_path, gnep, setting, epochs, batch):
    frames = (ROOT / 'examples/nep_train/train.xyz').read_text().splitlines(keepends=True)
    atoms = int(frames[0])
    (tmp_path / 'train.xyz').write_text(''.join(frames[:4 * (atoms + 2)]))
    (tmp_path / 'gnep.in').write_text(
        'type 2 Te Pb\ncutoff 6 4\nn_max 4 4\nbasis_size 8 8\nl_max 4\nneuron 30\n'
        'lambda_v 0\nseed 42\nstart_lr 0.002\nstop_lr 0.0000001\n'
        f'epoch {epochs}\nbatch {batch}\n{setting}\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True)
    steps = 4 // batch
    # loss.out records the rate used for the last update of each epoch.
    factors = [(steps - 1) / steps]
    periods = [3, 3] if setting.startswith('lr_cos_restart') else [epochs - 1]
    for period in periods:
        for i in range(1, period + 1):
            phase = (i * steps - 1) / (period * steps)
            c = np.cos(np.pi * phase / 2)**2
            factors.append(1 - (1 - c)**2 if setting == 'lr_schedule shoulder' else c)
    expected = 1.e-7 + (0.002 - 1.e-7) * np.array(factors)
    rates = np.loadtxt(tmp_path / 'loss.out', ndmin=2)[:, 8]
    np.testing.assert_allclose(rates, expected, rtol=0, atol=5.1e-8)


@pytest.mark.parametrize(
    'setting',
    ['lr_schedule', 'lr_schedule bad', 'lr_schedule shoulder extra',
     'lr_schedule shoulder\nlr_schedule cosine', 'lr_schedule shoulder\nlr_cos_restart 1',
     'lr_cos_restart 1\nlr_schedule shoulder'],
)
def test_gnep_invalid_learning_rate_schedule(tmp_path, gnep, setting):
    (tmp_path / 'gnep.in').write_text(f'type 2 Te Pb\n{setting}\n')
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and 'lr_schedule' in result.stdout + result.stderr


@pytest.mark.parametrize('value', ['', '0', '-1', '2.5', '1 2'])
def test_gnep_invalid_output_interval(tmp_path, gnep, value):
    (tmp_path / 'gnep.in').write_text(f'type 1 Ge\noutput_interval {value}\n')
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and 'output_interval' in result.stdout + result.stderr


def test_gnep_output_schedule(tmp_path, gnep):
    """Check ordered host snapshots, a partial batch and the last off-cycle report."""
    frames = [
        '1\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
        f'energy={n}{label}\nGe 10 10 10 {n} 0 0\n'
        for n, label in [(3, ''), (1, ' virial="1 0 0 0 1 0 0 0 1"'), (2, '')]
    ]
    settings = 'type 1 Ge\ncutoff 6 4\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\nbatch 2\nseed 42\n'
    for name, extra in [('default', ''), ('sparse', 'output_interval 3\n')]:
        run = tmp_path / name
        run.mkdir()
        for file in ('train.xyz', 'test.xyz'):
            (run / file).write_text(''.join(frames))
        (run / 'gnep.in').write_text(settings + 'epoch 11\n' + extra)
        subprocess.run([gnep], cwd=run, check=True)
        for split, refs in [('test', [3, 1, 2]), ('train', [1, 3, 2])]:
            for field, width in [('energy', 2), ('force', 6), ('virial', 12), ('stress', 12)]:
                values = np.loadtxt(run / f'{field}_{split}.out')
                assert values.shape == (3, width) and np.isfinite(values).all()
                if field in ('energy', 'force'):
                    np.testing.assert_array_equal(values[:, width // 2], refs)
    default = tmp_path / 'default'
    sparse = tmp_path / 'sparse'
    dense_loss = np.loadtxt(default / 'loss.out')
    np.testing.assert_array_equal(dense_loss[:, 0], np.arange(1, 12))
    np.testing.assert_array_equal(np.loadtxt(sparse / 'loss.out')[:, :9], dense_loss[[2, 5, 8, 10], :9])
    for file in ('gnep.restart', 'nep.txt', 'energy_test.out', 'force_test.out'):
        assert (default / file).read_bytes() == (sparse / file).read_bytes()
    for run, epoch in [(default, 10), (sparse, 11)]:
        energy = np.loadtxt(run / 'energy_train.out')
        rmse = np.sqrt(np.mean((energy[:, 0] - energy[:, 1]) ** 2))
        np.testing.assert_allclose(rmse, dense_loss[epoch - 1, 5], atol=1e-5, rtol=0)


def test_gnep_force_row_order(tmp_path, gnep):
    """A parallel output range may start inside a structure in a later training batch."""
    frames, atoms, batch = 129, 128, 7
    with (tmp_path / 'train.xyz').open('w') as stream:
        for i in range(frames):
            stream.write(
                f'{atoms}\nLattice="40 0 0 0 40 0 0 0 40" '
                f'Properties=species:S:1:pos:R:3:forces:R:3 energy={i * atoms}\n'
            )
            for j in range(atoms):
                stream.write(f'Ge {4 * (j % 8)} {4 * (j // 8 % 4)} {4 * (j // 32)} {i} {j} {-j}\n')
    (tmp_path / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 3 3\nn_max 0 0\nbasis_size 0 0\nl_max 2\nneuron 1\n'
        f'batch {batch}\nepoch 1\noutput_interval 2\nseed 42\n'
    )
    subprocess.run([gnep], cwd=tmp_path, check=True, timeout=90)
    batches = (frames + batch - 1) // batch
    order = [i for start in range(batches) for i in range(start, frames, batches)]
    index = np.tile(np.arange(atoms), frames)
    expected = np.column_stack((np.repeat(order, atoms), index, -index))
    forces = np.loadtxt(tmp_path / 'force_train.out')
    np.testing.assert_array_equal(forces[:, :3], np.zeros_like(expected))
    np.testing.assert_array_equal(forces[:, 3:], expected)


@pytest.mark.skipif(not Path('/dev/full').exists(), reason='requires a full device')
def test_gnep_prediction_write_failure(tmp_path, gnep):
    frame = ('1\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3:forces:R:3 '
             'energy=-1\nGe 10 10 10 0 0 0\n')
    for file in ('train.xyz', 'test.xyz'):
        (tmp_path / file).write_text(frame)
    (tmp_path / 'gnep.in').write_text('type 1 Ge\nepoch 2\nseed 42\n')
    (tmp_path / 'force_test.out').symlink_to('/dev/full')
    result = subprocess.run([gnep], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and 'force_test.out' in result.stderr
    assert 'CUDA Error' not in result.stderr


def _restart_run(gnep, folder, options='', *, success=True):
    folder.mkdir(exist_ok=True)
    structures = ''.join(
        f'2\nLattice="16 0 0 0 16 0 0 0 16" energy={-0.1 * i} '
        'Properties=species:S:1:pos:R:3:forces:R:3 '
        + ('virial="1 0 0 0 2 0 0 0 3"' if i % 2 else '')
        + f'\nGe 4 4 4 -1 0 0\nGe {6 + i / 10} 4 4 1 0 0\n'
        for i in range(7)
    )
    if not (folder / 'train.xyz').exists():
        (folder / 'train.xyz').write_text(structures)
    (folder / 'test.xyz').write_text(structures)
    (folder / 'gnep.in').write_text(
        'type 1 Ge\ncutoff 5 4\nn_max 1 1\nbasis_size 1 1\nl_max 2\nneuron 3\n'
        'batch 3\nepoch 13\nseed 42\nenergy_shift 1\n' + options
    )
    result = subprocess.run([gnep], cwd=folder, capture_output=True, text=True, timeout=60)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.mark.parametrize('schedule', ['', 'lr_schedule shoulder\n', 'lr_cos_restart 1 1 3 2 0.8\n'])
def test_gnep_exact_restart(gnep, tmp_path, schedule):
    continuous, stopped, resumed = [tmp_path / name for name in ('full', 'stop', 'resume')]
    _restart_run(gnep, continuous, schedule)
    # An output error at epoch 10 leaves the preceding published state intact.
    (stopped / 'force_train.out').mkdir(parents=True)
    assert 'force_train.out' in _restart_run(gnep, stopped, schedule, success=False)
    snapshot = (stopped / 'gnep.restart').read_bytes()
    assert b'# progress 9 27 ' in snapshot
    resumed.mkdir()
    (resumed / 'gnep.restart').write_bytes(snapshot)
    _restart_run(gnep, resumed, schedule + 'restart 1\n')
    np.testing.assert_array_equal(
        np.loadtxt(resumed / 'loss.out')[:, :9], np.loadtxt(continuous / 'loss.out')[9:, :9]
    )
    for name in ('gnep.restart', 'nep.txt', 'energy_test.out', 'force_test.out',
                 'virial_test.out', 'force_train.out'):
        assert (continuous / name).read_bytes() == (resumed / name).read_bytes()
    assert 'already completed' in _restart_run(gnep, resumed, schedule + 'restart 1\n', success=False)


def test_gnep_finetune(gnep, tmp_path):
    trained = tmp_path / 'trained'
    _restart_run(gnep, trained)
    for source in ('gnep.restart', 'nep.txt'):
        folder = tmp_path / source
        folder.mkdir()
        (folder / source).write_bytes((trained / source).read_bytes())
        log = _restart_run(gnep, folder, 'restart 2\nstart_lr 0.0001\n')
        assert 'Energy shift for' not in log
        assert b'# progress 13 39 ' in (folder / 'gnep.restart').read_bytes()
        assert np.loadtxt(folder / 'loss.out')[0, 8] == pytest.approx(0.0000667, abs=5e-8)
        assert (folder / 'nep.txt').read_bytes().split(b'@ q_scaler')[1] == (
            trained / 'nep.txt').read_bytes().split(b'@ q_scaler')[1]
    for name in ('gnep.restart', 'nep.txt', 'force_test.out'):
        assert (tmp_path / 'gnep.restart' / name).read_bytes() == (tmp_path / 'nep.txt' / name).read_bytes()


def test_gnep_restart_validation(gnep, tmp_path):
    restart = tmp_path / 'gnep.restart'
    assert 'gnep.restart' in _restart_run(gnep, tmp_path, 'restart 1\n', success=False)
    assert 'nep.txt' in _restart_run(gnep, tmp_path, 'restart 2\n', success=False)
    restart.write_text('bad\n')
    _restart_run(gnep, tmp_path, 'restart 0\n')
    good = restart.read_bytes()
    for source in (good[:-40], good.replace(b'# m ', b'# x '), good.split(b'#')[0]):
        restart.write_bytes(source)
        for mode in (1, 2):
            assert 'gnep.restart' in _restart_run(gnep, tmp_path, f'restart {mode}\n', success=False)
            assert restart.read_bytes() == source
    restart.write_bytes(good)
    for key in ('restart -1', 'restart 3', 'restart 1\nrestart 0', 'restart 2\nprediction 1',
                'restart 1\nstart_lr 0.02', 'restart 2\nzbl 2.0'):
        assert 'restart' in _restart_run(gnep, tmp_path, key + '\n', success=False)
        assert restart.read_bytes() == good
    with (tmp_path / 'train.xyz').open('a') as f:
        f.write('1\nLattice="16 0 0 0 16 0 0 0 16" energy=0 '
                'Properties=species:S:1:pos:R:3:forces:R:3\nGe 1 1 1 0 0 0\n')
    assert 'train.xyz' in _restart_run(gnep, tmp_path, 'restart 1\n', success=False)
    assert restart.read_bytes() == good
    _restart_run(gnep, tmp_path, 'restart 2\n')


def test_gnep_restart_compatibility(gnep, tmp_path):
    _restart_run(gnep, tmp_path)
    restart = tmp_path / 'gnep.restart'
    saved = restart.read_bytes()
    parameters = np.loadtxt(restart, dtype=np.float32)
    assert parameters.ndim == 1 and np.isfinite(parameters).all()
    assert 'Fine-tuning' in _restart_run(gnep, tmp_path)
    tuned = restart.read_bytes()
    restart.write_bytes(saved)
    _restart_run(gnep, tmp_path, 'restart 2\n')
    assert restart.read_bytes() == tuned
    np.savetxt(restart, parameters, fmt='%15.7e')
    assert 'Legacy gnep.restart' in _restart_run(gnep, tmp_path)
    assert b'# gnep_restart_version 2\n' in restart.read_bytes()
