"""Checks of the optional per-atom property force_weight:R:1 in train.xyz.

The weight of an atom multiplies its squared force error in the force term of the training loss.
It does not enter the RMSEs reported in loss.out or the *_train.out files, and it is not used for
test.xyz or in prediction mode. The comparisons below are exact: they rely on a seeded run being
reproducible, as test_nep_seed.py checks, and use weights that are powers of two or zero, for which
the weighted sums are identical in floating-point arithmetic. The four structures of the training
fixture are split into two batches so that the structures are reordered before training.
"""
import shutil
import subprocess

import numpy as np
import pytest

from conftest import TRAINING_DIR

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
    'batch': '2',
    'population': '10',
    'generation': '10',
    'output_interval': '1',
    'seed': '1',
}

PROPERTIES = 'Properties=species:S:1:pos:R:3:force:R:3'
IGNORED_MESSAGE = 'force_weight is used only in the training loss and is ignored here.'


def read_frames(path=TRAINING_DIR / 'train.xyz'):
    """The frames of an extended XYZ file, each as its list of lines."""
    lines = path.read_text().splitlines()
    frames = []
    start = 0
    while start < len(lines):
        num_atoms = int(lines[start])
        frames.append(lines[start : start + num_atoms + 2])
        start += num_atoms + 2
    return frames


def write_frames(path, frames):
    path.write_text(''.join('\n'.join(frame) + '\n' for frame in frames))


def with_force_weight(frame, weights, declaration='force_weight:R:1'):
    """The frame with one more column holding the given weight of each atom."""
    assert PROPERTIES in frame[1]
    comment = frame[1].replace(PROPERTIES, f'{PROPERTIES}:{declaration}')
    atoms = [f'{line} {weight}' for line, weight in zip(frame[2:], weights)]
    return [frame[0], comment] + atoms


def with_shifted_forces(frame, selected, shift):
    """The frame with shift added to every force component of the selected atoms."""
    atoms = []
    for line, is_selected in zip(frame[2:], selected):
        tokens = line.split()
        if is_selected:
            tokens[4:7] = [f'{float(token) + shift:.8f}' for token in tokens[4:7]]
        atoms.append(' '.join(tokens))
    return frame[:2] + atoms


def species(frame):
    return [line.split()[0] for line in frame[2:]]


def every_third_atom(frame, offset):
    return [(index + offset) % 3 == 0 for index in range(len(frame) - 2)]


def run_nep(directory, nep_command, frames, keywords=KEYWORDS, test_frames=None, model=None):
    """Run nep in a new directory with the given train.xyz, and test.xyz and nep.txt if given."""
    directory.mkdir()
    write_frames(directory / 'train.xyz', frames)
    if test_frames is not None:
        write_frames(directory / 'test.xyz', test_frames)
    if model is not None:
        shutil.copy(model, directory / 'nep.txt')
    (directory / 'nep.in').write_text(''.join(f'{key} {value}\n'
                                              for key, value in keywords.items()))
    return subprocess.run(
        [nep_command], cwd=directory, capture_output=True, text=True, check=False)


def train(directory, nep_command, frames, **arguments):
    result = run_nep(directory, nep_command, frames, **arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def read_loss(directory):
    """The columns of loss.out by name."""
    lines = (directory / 'loss.out').read_text().splitlines()
    names = next(line for line in lines if line.startswith('# columns')).split()[2:]
    data = np.loadtxt(directory / 'loss.out', ndmin=2)
    return {name: data[:, index] for index, name in enumerate(names)}


def assert_same_training(first, second):
    for name in ['loss.out', 'nep.txt']:
        assert (first / name).read_text() == (second / name).read_text(), name


@pytest.mark.parametrize('weighted_frames', [(0, 1, 2, 3), (1, 3)], ids=['all', 'some'])
def test_unit_weights_do_not_change_training(tmp_path, nep_command, weighted_frames):
    """A weight of one is the default, also for the frames of a file in which only some frames
    have the property."""
    frames = read_frames()
    weighted = [
        with_force_weight(frame, ['1.0'] * (len(frame) - 2)) if index in weighted_frames else frame
        for index, frame in enumerate(frames)
    ]
    train(tmp_path / 'plain', nep_command, frames)
    result = train(tmp_path / 'weighted', nep_command, weighted)
    num_weighted = len(weighted_frames)
    assert f'Number of configurations having force_weight = {num_weighted}.' in result.stdout
    assert 'Number of atoms with force_weight different from 1 = 0.' in result.stdout
    assert_same_training(tmp_path / 'plain', tmp_path / 'weighted')


def test_uniform_weight_scales_the_force_term(tmp_path, nep_command):
    """A weight of 4 on every atom multiplies the squared force errors by 4, which is the same
    training as lambda_f 2."""
    frames = read_frames()
    weighted = [with_force_weight(frame, ['4.0'] * (len(frame) - 2)) for frame in frames]
    train(tmp_path / 'by_lambda', nep_command, frames, keywords={**KEYWORDS, 'lambda_f': '2.0'})
    train(tmp_path / 'by_atom', nep_command, weighted)
    assert_same_training(tmp_path / 'by_lambda', tmp_path / 'by_atom')

    train(tmp_path / 'plain', nep_command, frames)
    assert (tmp_path / 'plain' / 'nep.txt').read_text() != \
        (tmp_path / 'by_atom' / 'nep.txt').read_text()


def test_zero_weight_removes_the_force_of_an_atom_from_the_loss(tmp_path, nep_command):
    """The target forces of atoms with zero weight do not influence the training, whichever atoms
    of whichever frame they are, while the reported force RMSE still includes them."""
    frames = read_frames()
    selections = [every_third_atom(frame, offset) for offset, frame in enumerate(frames)]
    shifted = [with_shifted_forces(frame, selected, 10.0)
               for frame, selected in zip(frames, selections)]
    original = [with_shifted_forces(frame, selected, 0.0)
                for frame, selected in zip(frames, selections)]

    def weights(value):
        return [[value if is_selected else '1.0' for is_selected in selected]
                for selected in selections]

    def weighted(source, value):
        return [with_force_weight(frame, frame_weights)
                for frame, frame_weights in zip(source, weights(value))]

    result = train(tmp_path / 'original', nep_command, weighted(original, '0.0'))
    num_selected = sum(sum(selected) for selected in selections)
    assert f'Number of atoms with force_weight different from 1 = {num_selected}.' in result.stdout
    train(tmp_path / 'shifted', nep_command, weighted(shifted, '0.0'))
    train(tmp_path / 'shifted_and_counted', nep_command, weighted(shifted, '1.0'))

    loss_original = read_loss(tmp_path / 'original')
    loss_shifted = read_loss(tmp_path / 'shifted')
    loss_counted = read_loss(tmp_path / 'shifted_and_counted')
    assert (tmp_path / 'original' / 'nep.txt').read_text() == \
        (tmp_path / 'shifted' / 'nep.txt').read_text()
    for name in ['total', 'L1', 'L2', 'rmse_energy_train']:
        assert np.array_equal(loss_original[name], loss_shifted[name]), name
    # a third of the target force components are off by 10 eV/A in the shifted set
    assert np.all(loss_shifted['rmse_force_train'] > loss_original['rmse_force_train'] + 1.0)
    # the first generation only prepares the training, so its total holds the regularization alone
    assert np.all(loss_counted['total'][1:] > loss_shifted['total'][1:] + 1.0)


def test_force_weight_in_test_xyz_is_ignored(tmp_path, nep_command):
    frames = read_frames()
    weighted_test = [with_force_weight(frame, ['0.0'] * (len(frame) - 2)) for frame in frames[2:]]
    keywords = {**KEYWORDS, 'batch': '1000'}
    train(tmp_path / 'plain', nep_command, frames[:2], keywords=keywords, test_frames=frames[2:])
    result = train(tmp_path / 'weighted', nep_command, frames[:2], keywords=keywords,
                   test_frames=weighted_test)
    assert IGNORED_MESSAGE in result.stdout
    assert_same_training(tmp_path / 'plain', tmp_path / 'weighted')


def test_force_weight_is_ignored_in_prediction(tmp_path, nep_command):
    frames = read_frames()
    weighted = [
        with_force_weight(frame, ['0.0' if symbol == 'Ti' else '8.0' for symbol in species(frame)])
        for frame in frames
    ]
    train(tmp_path / 'training', nep_command, frames)
    model = tmp_path / 'training' / 'nep.txt'
    keywords = {**KEYWORDS, 'prediction': '1'}
    train(tmp_path / 'plain', nep_command, frames, keywords=keywords, model=model)
    result = train(tmp_path / 'weighted', nep_command, weighted, keywords=keywords, model=model)
    assert IGNORED_MESSAGE in result.stdout
    assert (tmp_path / 'plain' / 'energy_train.out').read_text() == \
        (tmp_path / 'weighted' / 'energy_train.out').read_text()
    # the predicted forces can differ in the last printed digit between two identical runs
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'weighted' / 'force_train.out'),
                               np.loadtxt(tmp_path / 'plain' / 'force_train.out'),
                               rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    'declaration, valid, invalid, expected_text',
    [
        ('force_weight:R:1', '1.0', '-1.0',
         'train.xyz line 5: force_weight should be >= 0 and finite.'),
        ('force_weight:R:1', '1.0', '1e39',
         'train.xyz line 5: force_weight should be >= 0 and finite.'),
        ('force_weight:R:1', '1.0', 'nan', "Invalid real token 'nan': value must be finite."),
        ('force_weight:R:1', '1.0', 'inf', "Invalid real token 'inf': value must be finite."),
        ('force_weight:R:1', '1.0', '',
         'Number of items for an atom line mismatches properties.'),
        ('force_weight:R:1', '1.0', '1.0 1.0',
         'Number of items for an atom line mismatches properties.'),
        ('force_weight:R:2', '1.0 1.0', '1.0 1.0', 'force_weight must have property type R:1.'),
        ('force_weight:I:1', '1', '1', 'force_weight must have property type R:1.'),
        ('force_weight:R:1:force_weight:R:1', '1.0 1.0', '1.0 1.0',
         'Duplicate property or alias for force_weight.'),
    ],
    ids=['negative', 'float overflow', 'nan', 'inf', 'missing value', 'extra value',
         'two columns', 'integer type', 'duplicate'],
)
def test_invalid_force_weight_is_rejected(
        tmp_path, nep_command, declaration, valid, invalid, expected_text):
    """The third atom of the first frame, on line 5 of train.xyz, carries the invalid entry, or
    the declaration of the property on line 2 is invalid."""
    frames = read_frames()
    weights = [valid] * (len(frames[0]) - 2)
    weights[2] = invalid
    frames[0] = with_force_weight(frames[0], weights, declaration)
    result = run_nep(tmp_path / 'run', nep_command, frames)
    assert result.returncode != 0
    assert expected_text in result.stdout + result.stderr


def test_type_weight_keyword_points_to_force_weight(tmp_path, nep_command):
    result = run_nep(tmp_path / 'run', nep_command, read_frames(),
                     keywords={**KEYWORDS, 'type_weight': '1.0 0.5 2.0'})
    assert result.returncode != 0
    assert 'type_weight has been removed. Use the per-atom property force_weight:R:1' in \
        result.stdout + result.stderr
