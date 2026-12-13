"""Command IO smoke tests (Tier 1): dump_* commands.

Confirms each keyword runs without error (exit code 0) and produces a parseable output file of
the expected shape -- not physical correctness. See io_helpers.py's module docstring.

dump_dipole (and its rank-2 counterpart dump_polarizability) are covered in
test_io_tnep_commands.py, not here -- both strictly require a genuine TNEP model (not a qNEP
charge model) passed directly to the dump keyword,
which doesn't fit this file's calculator/model_type fixture pattern the way the rest of these
dump_* commands do.
"""
import os
import shutil
import subprocess
from pathlib import Path
from spin_analytic_model import analytic_model
from validate_spin_multigpu import frame as read_spin_restart_frame
from validate_spin_multigpu import structure as spin_restart_structure
from validate_spin_multigpu import write_xyz as write_spin_restart_xyz
import re

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.cell import Cell
from ase.io import read
from calorine.gpumd import read_xyz

from conftest import MODELS_DIR, make_bulk_C, make_bulk_perovskite
from io_helpers import (
    BASE_N_STEPS, CommandIOCase, combine_io_cases, run_and_check, run_command_io_case,
)
from io_model_cases import (
    ALL_MODELS, CHARGE_MODELS, NEUTRAL_MODELS, PARSER_MODELS,
    REPRESENTATIVE_MODELS, io_models,
)

# Output layout and syntax are independent of the potential. Keep neutral and
# charged examples, plus explicit cell/species checks where relevant.
_XYZ_NEUTRAL = (('bulk_C', 'nep'),)
_XYZ_LAYOUT_MODELS = (*_XYZ_NEUTRAL, ('bulk_perovskite', 'qnep_mode2'))
from test_parsing import read_thermo_out

pytestmark = pytest.mark.fast

# The AMBER convention specifies forces in kcal/mol/A while GPUMD works in eV/A, so the file
# carries them converted. Repeated here rather than imported, so that a change to the factor in
# dump_netcdf.cu has to be made deliberately in both places.
EV_TO_KCAL_PER_MOL = 23.06054783061903

POSITION_OPTIONS = {
    'wrapped': [],
    'unwrapped': ['unwrapped_position_only'],
    'both': ['unwrapped_position'],
}


def _check_thermo_format(path):
    data = read_thermo_out(path)
    assert data.shape[1] == 18


def _check_xyz_multi_frame(path, natoms):
    frames = read(path, index=':')
    assert len(frames) >= 1
    assert len(frames[0]) == natoms


def _check_natoms_single_frame(path, natoms):
    atoms = read_xyz(str(path))
    assert len(atoms) == natoms


def _significant_digits(token):
    """Counts the significant digits of a number as gpumd formatted it, ignoring the sign, the
    decimal point, any exponent, and leading zeros."""
    mantissa = token.split('e')[0].split('E')[0]
    return len(mantissa.replace('-', '').replace('.', '').lstrip('0'))


def _max_atom_row_digits(path, natoms):
    """Largest number of significant digits over every per-atom column of the first frame. The
    species column is skipped, and so is the comment line."""
    lines = path.read_text().splitlines()
    return max(
        _significant_digits(token)
        for line in lines[2:2 + natoms] for token in line.split()[1:])


def _comment_line(path):
    return path.read_text().splitlines()[1]


def _comment_fields(path):
    """Parses the extended XYZ comment line into {key: [value, ...]}, accepting both the bare
    (energy=-1.5) and the quoted (virial="1 2 3 ...") spellings."""
    fields = {}
    for match in re.finditer(r'(\w+)=(?:"([^"]*)"|(\S+))', _comment_line(path)):
        raw = match.group(2) if match.group(2) is not None else match.group(3)
        fields[match.group(1)] = raw.split()
    return fields


def _quoted_field_text(path, key):
    """The raw text inside the quotes of a `key="..."` comment-line field, needed where the exact
    spacing matters and splitting on whitespace would hide it."""
    match = re.search(rf'{key}="([^"]*)"', _comment_line(path))
    assert match is not None, f'{key} is missing from the comment line'
    return match.group(1)


def _check_double_precision(path, natoms):
    """`precision double` must write enough significant digits to recover a double exactly, which
    the default `single` setting (nine digits) does not. Counting digits in the raw text is the
    only way to see this, since reading through ase would hide it."""
    _check_xyz_multi_frame(path, natoms)
    digits = _max_atom_row_digits(path, natoms)
    assert digits > 9, f'expected more than 9 significant digits, found {digits}'


def _build_case(name, natoms):
    """Builds the CommandIOCase for `name` freshly per test invocation, since several
    parse_check callbacks need natoms, which is only known once the structure fixture runs."""
    cases = {
        'dump_thermo': CommandIOCase(
            name='dump_thermo', run_in_lines=[('dump_thermo', 1)],
            expected_output_files=['thermo.out'], parse_check=_check_thermo_format),
        'dump_restart': CommandIOCase(
            name='dump_restart', run_in_lines=[('dump_restart', 1)],
            expected_output_files=['restart.xyz'],
            parse_check=lambda p: _check_natoms_single_frame(p, natoms)),
        'dump_xyz': CommandIOCase(
            name='dump_xyz', run_in_lines=[('dump_xyz', [1, 'dump_xyz_test.xyz'])],
            expected_output_files=['dump_xyz_test.xyz'],
            parse_check=lambda p: _check_xyz_multi_frame(p, natoms)),
        'dump_xyz_group': CommandIOCase(
            name='dump_xyz_group',
            run_in_lines=[('dump_xyz', [1, 'group.xyz', 'group', 0, 1])],
            expected_output_files=['group.xyz'], n_groups=2,
            parse_check=lambda p: _check_xyz_multi_frame(p, natoms - natoms // 2)),
        'dump_xyz_precision': CommandIOCase(
            name='dump_xyz_precision',
            run_in_lines=[('dump_xyz', [1, 'precise.xyz', 'precision', 'double', 'force'])],
            expected_output_files=['precise.xyz'],
            parse_check=lambda p: _check_double_precision(p, natoms)),
    }
    return cases[name]


DUMP_COMMAND_CASE_NAMES = [
    'dump_thermo', 'dump_restart', 'dump_xyz', 'dump_xyz_group', 'dump_xyz_precision',
]


@io_models(_XYZ_LAYOUT_MODELS)
def test_command_io(tmp_path, structure, model_path, model_type, gpumd_command):
    case = combine_io_cases(
        'dump_outputs', [_build_case(name, len(structure)) for name in DUMP_COMMAND_CASE_NAMES])
    run_and_check(tmp_path, structure, model_path, model_type, gpumd_command, case)


@pytest.mark.parametrize('triclinic', [False, True])
@pytest.mark.parametrize('periodic_z', [False, True])
@pytest.mark.parametrize('position_mode', ['unwrapped', 'both'])
def test_dump_xyz_position_crosses_boundaries(
        tmp_path, gpumd_command, triclinic, periodic_z, position_mode):
    """Each coordinate mode must enable periodic tracking, also for selected groups."""
    cell = np.diag([20.0, 20.0, 20.0])
    if triclinic:
        cell[1, 0] = 3.0
        cell[2, :2] = [2.0, 4.0]
    atoms = Atoms('C3', cell=cell, pbc=[True, True, periodic_z],
                  scaled_positions=[[0.998, 0.35, 0.6], [0.6, 0.002, 0.4],
                                    [0.3, 0.6, 0.998]])
    # Keep one atom several periodic images away at input to check its initial image counters.
    atoms.positions[0] += 5 * cell[0] - 6 * cell[1]
    # All pair distances exceed the model's 7 Angstrom cutoff, so motion is uniform.
    velocity = np.diag([0.004, -0.004, 0.004]) @ cell
    atoms.new_array('vel', velocity)  # model.xyz velocities are in Angstrom/fs
    case = CommandIOCase(
        name='dump_xyz_position_boundaries', skip_base_block=True,
        groupings=[[[0, 2], [1]]],
        run_in_lines=[
            ('time_step', 1),
            ('ensemble', 'nve'),
            ('dump_xyz', [2, 'unwrapped.xyz', *POSITION_OPTIONS[position_mode],
                          'precision', 'double', 'velocity']),
            ('dump_xyz', [2, 'group.xyz', 'velocity', 'group', 0, 0,
                          'precision', 'double', *POSITION_OPTIONS[position_mode]]),
            ('dump_xyz', [2, 'wrapped.xyz',
                          'precision', 'double', 'velocity']),
            ('run', 6),
        ])
    result = run_command_io_case(
        tmp_path, atoms, MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
    assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'
    properties = 'species:S:1:pos:R:3:vel:R:3'
    if position_mode == 'both':
        properties += ':unwrapped_position:R:3'
    assert _comment_fields(tmp_path / 'unwrapped.xyz')['Properties'] == [properties]
    frames = read(tmp_path / 'unwrapped.xyz', index=':')
    groups = read(tmp_path / 'group.xyz', index=':')
    wrapped = read(tmp_path / 'wrapped.xyz', index=':')
    assert len(frames) == len(groups) == len(wrapped) == 3
    for step, frame, group, folded in zip([2, 4, 6], frames, groups, wrapped):
        expected = atoms.positions + step * velocity
        unwrapped = frame.positions if position_mode == 'unwrapped' else frame.arrays['unwrapped_position']
        np.testing.assert_allclose(unwrapped, expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(frame.arrays['vel'], velocity, rtol=0, atol=1e-10)
        if position_mode == 'unwrapped':
            assert frame.info['position_mode'] == 'unwrapped'
            assert 'unwrapped_position' not in frame.arrays
        else:
            np.testing.assert_array_equal(frame.positions, folded.positions)
            np.testing.assert_array_equal(group.arrays['unwrapped_position'], unwrapped[[0, 2]])
        np.testing.assert_array_equal(frame.pbc, atoms.pbc)
        np.testing.assert_array_equal(group.positions, frame.positions[[0, 2]])
        np.testing.assert_array_equal(group.arrays['vel'], frame.arrays['vel'][[0, 2]])
        fractional = expected @ np.linalg.inv(cell)
        fractional[:, atoms.pbc] %= 1.0
        np.testing.assert_allclose(folded.positions, fractional @ cell, rtol=0, atol=1e-8)
        assert 'position_mode' not in folded.info
        assert 'unwrapped_position' not in folded.arrays


@pytest.mark.parametrize('precision', ['single', 'double'])
@io_models(_XYZ_LAYOUT_MODELS)
def test_dump_xyz_both_matches_single_coordinate_modes(
        tmp_path, structure, model_path, model_type, gpumd_command, precision):
    """Both coordinate sets and velocities must retain the requested output precision."""
    case = CommandIOCase(
        name='dump_xyz_position_both',
        run_in_lines=[
            ('dump_xyz', [1, f'{mode}.xyz', *POSITION_OPTIONS[mode], 'velocity', 'precision', precision])
            for mode in ('wrapped', 'unwrapped', 'both')])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'
    wrapped_frames = read(tmp_path / 'wrapped.xyz', index=':')
    only_frames = read(tmp_path / 'unwrapped.xyz', index=':')
    both_frames = read(tmp_path / 'both.xyz', index=':')
    assert len(wrapped_frames) == len(only_frames) == len(both_frames) == BASE_N_STEPS
    for wrapped, only, both in zip(wrapped_frames, only_frames, both_frames):
        np.testing.assert_array_equal(wrapped.positions, both.positions)
        np.testing.assert_array_equal(only.positions, both.arrays['unwrapped_position'])
        np.testing.assert_array_equal(wrapped.arrays['vel'], both.arrays['vel'])
        np.testing.assert_array_equal(only.arrays['vel'], both.arrays['vel'])

    assert _comment_fields(tmp_path / 'both.xyz')['Properties'] == [
        'species:S:1:pos:R:3:vel:R:3:unwrapped_position:R:3']
    rows = [line.split() for line in (tmp_path / 'both.xyz').read_text().splitlines()[2:2 + len(structure)]]
    for columns in (slice(1, 4), slice(4, 7), slice(7, 10)):
        digits = max(_significant_digits(token) for row in rows for token in row[columns])
        if precision == 'single':
            assert digits <= 9
        else:
            assert 9 < digits <= 17


def test_dump_xyz_position_mode_preserves_velocity_reinitialization(tmp_path, gpumd_command):
    """Changing the output coordinates must not change a later seeded velocity command."""
    atoms = Atoms('C4', cell=[40, 40, 40], pbc=True,
                  positions=[[2, 2, 2], [20, 2, 2], [2, 20, 2], [2, 2, 20]])
    velocities = {}
    for mode, options in POSITION_OPTIONS.items():
        directory = tmp_path / mode
        case = CommandIOCase(
            name='dump_xyz_velocity_reinitialization', skip_base_block=True,
            run_in_lines=[
                ('velocity', [300, 'seed', 42]),
                ('time_step', 1),
                ('ensemble', 'nve'),
                ('dump_xyz', [10, 'trajectory.xyz', *options]),
                ('run', 20),
                ('velocity', [300, 'seed', 123]),
                ('time_step', 0),
                ('ensemble', 'nve'),
                ('dump_xyz', [1, 'reinitialized.xyz', 'velocity', 'precision', 'double']),
                ('run', 1),
            ])
        result = run_command_io_case(
            directory, atoms, MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
        assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'
        velocities[mode] = read(directory / 'reinitialized.xyz').arrays['vel']
    np.testing.assert_array_equal(velocities['unwrapped'], velocities['wrapped'])
    np.testing.assert_array_equal(velocities['both'], velocities['wrapped'])


@io_models(_XYZ_NEUTRAL)
def test_dump_xyz_split_matches_unsplit_across_runs(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Splitting changes file boundaries, not frames, including after a second run command."""
    case = CommandIOCase(
        name='dump_xyz_split',
        run_in_lines=[
            ('velocity', [300, 'seed', 42]),
            ('time_step', 1),
            ('ensemble', 'nve'),
            ('dump_xyz', [1, 'split.xyz', 'split', 2, 'force']),
            ('dump_xyz', [1, 'unsplit.xyz', 'force']),
            ('run', 5),
            ('ensemble', 'nve'),
            ('dump_xyz', [1, 'split.xyz', 'split', 2, 'force']),
            ('dump_xyz', [1, 'unsplit.xyz', 'force']),
            ('run', 3),
        ],
        skip_base_block=True,
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'

    chunks = [tmp_path / f'split_{index:04d}.xyz' for index in range(1, 6)]
    assert sorted(tmp_path.glob('split_*.xyz')) == chunks
    frame_counts = [len(read(path, index=':')) for path in chunks]
    assert frame_counts == [2, 2, 1, 2, 1]
    assert b''.join(path.read_bytes() for path in chunks) == (
        tmp_path / 'unsplit.xyz').read_bytes()


@io_models(_XYZ_LAYOUT_MODELS)
def test_dump_xyz_comment_line_is_well_formed(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Lattice, virial, and stress go through Dump_XYZ::print_tensor, which loops over the nine
    values reusing the precision format string and skips that format's leading space for the first
    value only. Nothing else pins that down, so a later edit to the format could corrupt the cell
    or the stress while every other test still passed."""
    case = CommandIOCase(
        name='dump_xyz_comment_line',
        run_in_lines=[('dump_xyz', [1, 'comment.xyz', 'virial'])],
        expected_output_files=['comment.xyz'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout
    path = tmp_path / 'comment.xyz'

    fields = _comment_fields(path)
    for key in ('Lattice', 'virial', 'stress'):
        assert len(fields[key]) == 9, f'{key} should carry nine values, got {fields[key]}'
        # no leading space directly after the opening quote, which is what skipping the first
        # value's leading space is for
        assert not _quoted_field_text(path, key).startswith(' '), f'{key} has a leading space'

    frame = read(path, index=0)
    np.testing.assert_allclose(frame.cell.array, structure.cell.array, atol=1e-6)

    # energy on the comment line is the potential energy, matching thermo.out's U column
    potential_energy = read_thermo_out(tmp_path / 'thermo.out')[0, 2]
    assert np.isfinite(float(fields['energy'][0]))
    np.testing.assert_allclose(float(fields['energy'][0]), potential_energy, rtol=1e-6)

    for key in ('virial', 'stress'):
        tensor = np.array(fields[key], dtype=float).reshape(3, 3)
        np.testing.assert_allclose(tensor, tensor.T, atol=0, rtol=0,
                                   err_msg=f'{key} should be written symmetrically')
    assert frame.get_stress().shape == (6,)


@io_models(_XYZ_LAYOUT_MODELS)
def test_dump_xyz_precision_reaches_the_comment_line(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """`precision` must apply to the comment-line tensors too, not only the per-atom columns.
    Both files come from one run, so they describe the same trajectory and are directly
    comparable."""
    case = CommandIOCase(
        name='dump_xyz_comment_precision',
        run_in_lines=[
            ('dump_xyz', [1, 'single.xyz', 'virial']),
            ('dump_xyz', [1, 'double.xyz', 'virial', 'precision', 'double']),
        ],
        expected_output_files=['single.xyz', 'double.xyz'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout

    single = _comment_fields(tmp_path / 'single.xyz')
    double = _comment_fields(tmp_path / 'double.xyz')
    for key in ('energy', 'virial', 'stress'):
        single_digits = max(_significant_digits(token) for token in single[key])
        double_digits = max(_significant_digits(token) for token in double[key])
        assert single_digits <= 9, f'{key} under the default should hold at most 9 digits'
        assert double_digits > single_digits, (
            f'precision double did not widen {key}: {single_digits} vs {double_digits} digits')


@io_models(_XYZ_NEUTRAL)
def test_dump_xyz_default_precision_is_single(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The default is single precision, and asking for it explicitly changes nothing. Without this
    the default could be flipped in dump_xyz.cuh and the suite would stay green."""
    case = CommandIOCase(
        name='dump_xyz_default_precision',
        run_in_lines=[
            ('dump_xyz', [1, 'default.xyz', 'force']),
            ('dump_xyz', [1, 'explicit.xyz', 'force', 'precision', 'single']),
        ],
        expected_output_files=['default.xyz', 'explicit.xyz'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout

    default_text = (tmp_path / 'default.xyz').read_text()
    assert default_text == (tmp_path / 'explicit.xyz').read_text(), (
        'an explicit `precision single` should be identical to the default')
    digits = _max_atom_row_digits(tmp_path / 'default.xyz', len(structure))
    assert digits <= 9, f'the default should hold at most 9 significant digits, found {digits}'


def test_dump_xyz_precision_is_independent_of_magnitude(tmp_path, gpumd_command):
    """The reason the precision option exists. Output used to be a fixed %.8f, which spends its
    digits on absolute scale, so a force of order 1e-5 kept only about four significant digits and
    anything below 1e-8 was written as zero. The %g formats now used keep the same relative
    precision at any magnitude.

    An unrattled diamond cell is used because its forces are small (order 1e-5), which is exactly
    where a fixed-decimal format loses out. The double-precision file is the reference: under the
    old format the single-precision relative error here would have been about 1e-4."""
    atoms = bulk('C', 'diamond', 3.57, cubic=True)
    case = CommandIOCase(
        name='dump_xyz_small_forces',
        run_in_lines=[
            ('time_step', 0),
            ('ensemble', 'nve'),
            ('dump_xyz', [1, 'single.xyz', 'force']),
            ('dump_xyz', [1, 'double.xyz', 'force', 'precision', 'double']),
            ('run', 1),
        ],
        expected_output_files=['single.xyz', 'double.xyz'],
        skip_base_block=True)
    result = run_command_io_case(
        tmp_path, atoms, MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
    assert result.returncode == 0, result.stdout

    single = read(tmp_path / 'single.xyz', index=0).get_forces()
    double = read(tmp_path / 'double.xyz', index=0).get_forces()
    assert np.max(np.abs(double)) < 1e-3, (
        'this check is only meaningful on a near-force-free configuration, but the forces are '
        f'{np.max(np.abs(double)):.3e}')
    assert np.all(single != 0.0), 'small forces must not be flattened to zero'
    relative_error = np.max(np.abs(single - double) / np.abs(double))
    assert relative_error < 1e-8, (
        f'relative error {relative_error:.3e} is too large for nine significant digits')


@io_models(ALL_MODELS)
def test_dump_xyz_per_atom_virial_is_consistent_with_the_total(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The per-atom virial columns must add up to the total virial on the comment line.

    Note what this can and cannot catch. The comment-line total is produced by summing the very
    same per-atom array the columns come from, so a contribution missing from that array is
    missing from both sides and cancels. What this does pin down is the nine-component column
    ordering, the row-major reshape, and the fact that the comment line keeps only the six
    independent components. The reciprocal-space guard is the PPPM-versus-Ewald test below."""
    case = CommandIOCase(
        name='dump_xyz_virial_total',
        run_in_lines=[
            ('dump_xyz', [1, 'virial.xyz', 'virial', 'precision', 'double', 'group', 0, 0]),
        ],
        expected_output_files=['virial.xyz'], n_groups=1)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout
    path = tmp_path / 'virial.xyz'

    per_atom = read(path, index=0).arrays['virial'].reshape(-1, 3, 3).sum(axis=0)
    total = np.array(_comment_fields(path)['virial'], dtype=float).reshape(3, 3)
    # the comment line symmetrizes, keeping only six independent components, so compare those
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        np.testing.assert_allclose(
            per_atom[i, j], total[i, j], rtol=1e-6, atol=1e-8,
            err_msg=f'per-atom virial component ({i}, {j}) does not sum to the total')


def _dumped_per_atom_virial(directory, structure, model_path, model_type, gpumd_command, kspace):
    """Runs one qNEP single point with the given reciprocal-space method and returns the per-atom
    virial as an (natoms, 9) array."""
    directory.mkdir()
    case = CommandIOCase(
        name=f'dump_xyz_virial_{kspace}',
        prelude_lines=[('kspace', kspace)],
        run_in_lines=[('dump_xyz', [1, 'virial.xyz', 'virial', 'precision', 'double'])],
        expected_output_files=['virial.xyz'])
    result = run_command_io_case(
        directory, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, f'kspace {kspace} failed:\n{result.stdout}'
    return read(directory / 'virial.xyz', index=0).arrays['virial']


@io_models(CHARGE_MODELS)
def test_dump_xyz_per_atom_virial_agrees_between_pppm_and_ewald(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Regression guard for check_need_peratom_virial in utilities/read_file.cu, which decides
    whether per-atom virials are accumulated at all by scanning the tokens of every dump_xyz line
    for `virial`. The reworked syntax moved every token on that line and put `group` and
    `precision` tokens beside them.

    That flag gates only the PPPM reciprocal-space contribution (force/pppm.cu), so the two
    methods have to be compared against each other: with the scan broken, the PPPM virial silently
    loses its k-space part while Ewald keeps it. Tolerances match test_kspace_consistency.py, where
    the same two methods are compared on energies and forces."""

    pppm = _dumped_per_atom_virial(
        tmp_path / 'pppm', structure, model_path, model_type, gpumd_command, 'pppm')
    ewald = _dumped_per_atom_virial(
        tmp_path / 'ewald', structure, model_path, model_type, gpumd_command, 'ewald')

    assert pppm.shape == ewald.shape == (len(structure), 9)
    assert np.max(np.abs(ewald)) > 0, 'the reference virial is identically zero, nothing to compare'
    np.testing.assert_allclose(pppm, ewald, rtol=1e-2, atol=5e-3)


@io_models(_XYZ_LAYOUT_MODELS)
def test_dump_xyz_column_order_does_not_follow_argument_order(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The per-atom columns are emitted in an order fixed by the code, not in the order the
    quantities were requested, so reversing the keywords must produce an identical file."""
    quantities = ['mass', 'velocity', 'force', 'potential', 'virial']
    case = CommandIOCase(
        name='dump_xyz_column_order',
        run_in_lines=[
            ('dump_xyz', [1, 'forward.xyz'] + quantities),
            ('dump_xyz', [1, 'reversed.xyz'] + quantities[::-1]),
        ],
        expected_output_files=['forward.xyz', 'reversed.xyz'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout

    forward = tmp_path / 'forward.xyz'
    assert _comment_fields(forward)['Properties'] == \
        _comment_fields(tmp_path / 'reversed.xyz')['Properties']
    assert forward.read_text() == (tmp_path / 'reversed.xyz').read_text()
    assert _comment_fields(forward)['Properties'][0] == (
        'species:S:1:pos:R:3:mass:R:1:vel:R:3:forces:R:3:energy_atom:R:1:virial:R:9')


@io_models(_XYZ_NEUTRAL)
def test_dump_xyz_group_labels_match_the_groupings(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """`group_labels` writes one integer column per grouping method."""
    case = CommandIOCase(
        name='dump_xyz_group_labels',
        run_in_lines=[('dump_xyz', [1, 'labels.xyz', 'group_labels'])],
        expected_output_files=['labels.xyz'], n_groups=2)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout
    path = tmp_path / 'labels.xyz'

    assert _comment_fields(path)['Properties'][0].endswith(':group:I:1')
    labels = read(path, index=0).arrays['group']
    half = len(structure) // 2
    expected = np.array([0] * half + [1] * (len(structure) - half))
    np.testing.assert_array_equal(labels.reshape(-1), expected)


@io_models(_XYZ_NEUTRAL)
def test_dump_xyz_writes_one_file_per_frame_for_a_starred_name(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """A file name ending in a star writes one file per frame, with the star replaced by the step
    number. This replaced the `separated` flag of the removed dump_exyz."""
    case = CommandIOCase(
        name='dump_xyz_separated',
        run_in_lines=[('dump_xyz', [1, 'frame.xyz*'])],
        expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode == 0, result.stdout

    produced = sorted(tmp_path.glob('frame.xyz*'))
    assert len(produced) == BASE_N_STEPS, (
        f'expected {BASE_N_STEPS} per-frame files, got {[p.name for p in produced]}')
    assert {p.name for p in produced} == {f'frame.xyz{step}' for step in range(1, BASE_N_STEPS + 1)}
    for path in produced:
        # the format has to be named, since ase cannot infer it from the step-numbered suffix
        frames = read(path, index=':', format='extxyz')
        assert len(frames) == 1
        assert len(frames[0]) == len(structure)


def _deposition_slab():
    """A diamond slab with vacuum along z, for the deposited atoms to land on."""
    slab = bulk('C', 'diamond', 3.57, cubic=True).repeat((2, 2, 3))
    slab.center(vacuum=6, axis=2)
    return slab


def test_deposition_generates_a_usable_dump_xyz_line(tmp_path, gpumd_command):
    """main_gpumd/deposition.cu builds a dump_xyz line as a runtime string, one per subrun, and
    appends `group_labels` when the model carries groupings. Nothing else covers it, so a stale
    argument order or quantity name there would break every deposition run while the rest of the
    suite stayed green.

    A slab with vacuum along z is built here rather than reusing the shared structure fixtures,
    since deposition needs somewhere to deposit into."""
    slab = _deposition_slab()
    case = CommandIOCase(
        name='deposition',
        run_in_lines=[('deposit', [5, 2, 20, 'atom', 'C', 2, -0.05])],
        expected_output_files=[], n_groups=2)
    result = run_command_io_case(
        tmp_path, slab, MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
    assert result.returncode == 0, result.stdout

    # the generated line, recoverable because deposition rewrites run.in in place for each subrun
    dump_lines = [line for line in (tmp_path / 'run.in').read_text().splitlines()
                  if line.startswith('dump_xyz')]
    assert dump_lines, 'deposition did not generate a dump_xyz line'
    for line in dump_lines:
        tokens = line.split()
        assert tokens[1].isdigit(), f'the interval should come first now, got {line!r}'
        assert tokens[2].startswith('deposited_')
        assert 'group_labels' in tokens, f'expected the renamed quantity in {line!r}'
        assert 'group' not in tokens, f'{line!r} still uses the old quantity name'

    produced = sorted(tmp_path.glob('deposited_*.xyz'))
    assert produced, 'deposition produced no per-subrun dump files'
    atom_counts = []
    for path in produced:
        frame = read(path, index=0)
        assert 'group' in frame.arrays, f'{path.name} is missing the group-label column'
        assert 'vel' in frame.arrays, f'{path.name} is missing the velocity columns'
        atom_counts.append(len(frame))
    assert atom_counts == sorted(atom_counts) and atom_counts[-1] > atom_counts[0], (
        f'atom count should grow as atoms are deposited, got {atom_counts}')


def test_deposit_rejects_a_numeric_species(tmp_path, gpumd_command):
    """deposit names the deposited species by element symbol. A type index is refused rather
    than read as one of the numbers that follow it, so the message is what is asserted."""
    case = CommandIOCase(
        name='deposition_numeric_species',
        run_in_lines=[('deposit', [5, 2, 20, 'atom', 0, 2, -0.05])],
        expected_output_files=[], n_groups=2)
    result = run_command_io_case(
        tmp_path, _deposition_slab(), MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
    output = result.stdout + result.stderr
    assert result.returncode != 0, 'a numeric deposit species was accepted'
    assert 'should be specified using an element symbol' in output, output


INVALID_DUMP_XYZ_ARGUMENTS = [
    ([1, 'f.xyz', 'unwrapped_position', 'unwrapped_position_only'], 'mutually exclusive'),
    ([1, 'f.xyz', 'unwrapped_position_only', 'unwrapped_position'], 'mutually exclusive'),
    ([1, 'f.xyz', 'unwrapped_position_only', 'unwrapped_position_only'], 'more than once'),
    ([1, 'f.xyz', 'position', 'wrapped'], 'Unrecognized argument'),
    ([1, 'f.xyz', 'position', 'unwrapped'], 'Unrecognized argument'),
    ([1, 'f.xyz', 'position', 'both'], 'Unrecognized argument'),
    ([1, 'f.xyz', 'forcee'], 'Unrecognized argument'),
    ([1, 'f.xyz', 'group', 0, 0, 'group', 0, 0], 'more than once'),
    ([1, 'f.xyz', 'precision', 'double', 'precision', 'single'], 'more than once'),
    ([1, 'f.xyz', 'force', 'force'], 'more than once'),
    ([1, 'f.xyz', 'precision', 'triple'], 'Invalid precision'),
    # a bare `group` is how the quantity now called `group_labels` used to be spelled
    ([1, 'f.xyz', 'velocity', 'group'], 'group_labels'),
    ([1, 'f.xyz', 'group', 0], 'group_labels'),
    # the old syntax used -1 to mean the whole system, which is now spelled by omitting the option
    ([1, 'f.xyz', 'group', -1, 0], 'Grouping method'),
    ([1], 'at least 2 parameters'),
    ([0, 'f.xyz'], 'dump interval'),
]


@pytest.mark.parametrize('args, expected_message', INVALID_DUMP_XYZ_ARGUMENTS)
@io_models(_XYZ_NEUTRAL)
def test_invalid_dump_xyz_arguments_are_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, args, expected_message):
    """Invalid options must fail with a useful message. Check the message as well as the exit
    code so that a failure for an unrelated reason cannot make the test pass."""
    case = CommandIOCase(
        name='dump_xyz_invalid', run_in_lines=[('dump_xyz', args)],
        expected_output_files=[], n_groups=1)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode != 0, f'dump_xyz {args} unexpectedly succeeded'
    assert expected_message in result.stdout + result.stderr, (
        f'dump_xyz {args} did not report {expected_message!r}\nstdout:\n{result.stdout}')


@io_models(_XYZ_NEUTRAL)
def test_dump_xyz_group_labels_without_a_grouping_method_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """With no grouping method the Properties field would read group:I:0, which ase cannot parse
    ("need at least one array to concatenate"), so gpumd must refuse rather than write a file that
    looks fine and is unreadable."""
    case = CommandIOCase(
        name='dump_xyz_group_labels_no_groups',
        run_in_lines=[('dump_xyz', [1, 'labels.xyz', 'group_labels'])],
        expected_output_files=[], n_groups=0)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode != 0, 'group_labels without a grouping method should be refused'
    assert 'grouping method' in result.stdout + result.stderr, result.stdout


REMOVED_COMMANDS = [
    ('dump_position', 1),
    ('dump_velocity', 1),
    ('dump_force', 1),
    ('dump_exyz', [1, 1, 1, 1]),
    # the positional form, leading with <grouping_method> <group_id>
    ('dump_xyz', [-1, 0, 1, 'dump.xyz']),
]


@pytest.mark.parametrize('keyword, args', REMOVED_COMMANDS)
@io_models(_XYZ_NEUTRAL)
def test_removed_commands_are_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, keyword, args):
    """The removed keywords, and the old dump_xyz argument order, must fail with a message naming
    dump_xyz rather than being silently ignored or hitting a generic parse error."""
    case = CommandIOCase(
        name=keyword, run_in_lines=[(keyword, args)], expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    assert result.returncode != 0, f'{keyword}: gpumd unexpectedly succeeded'
    assert 'dump_xyz' in result.stdout + result.stderr, (
        f'{keyword}: error message does not point at dump_xyz\nstdout:\n{result.stdout}')


_NETCDF_DISABLED = 'dump_netcdf is available only when USE_NETCDF flag is set'


@pytest.fixture(scope='module')
def _netcdf_support_cache():
    return {}


@pytest.fixture(autouse=True)
def _check_netcdf_support(request, tmp_path_factory, _netcdf_support_cache):
    # Only NetCDF tests need this probe. Check the actual binary, not a local
    # makefile or the presence of the optional Python reader. Unsupported
    # binaries must not be launched once for every invalid NetCDF input.
    if 'netcdf' not in request.node.originalname:
        return
    command = request.getfixturevalue('gpumd_command')
    if command not in _netcdf_support_cache:
        directory = tmp_path_factory.mktemp('netcdf_probe')
        case = CommandIOCase(
            name='netcdf_probe', run_in_lines=[('dump_netcdf', [1, 'probe.nc', 'velocity'])],
            expected_output_files=['probe.nc'])
        result = run_command_io_case(directory, make_bulk_C(), MODELS_DIR / 'nep_C.txt',
                                     'nep', command, case)
        output = result.stdout + result.stderr
        if _NETCDF_DISABLED in output:
            _netcdf_support_cache[command] = False
        else:
            assert result.returncode == 0, output
            assert (directory / 'probe.nc').is_file(), output
            _netcdf_support_cache[command] = True
    if not _netcdf_support_cache[command]:
        pytest.skip('gpumd binary was built without USE_NETCDF')


def _skip_without_netcdf(output):
    # The probe has already established support. An unexpected disabled
    # diagnostic here is a failure, not another reason to skip.
    assert _NETCDF_DISABLED not in output, output


def _check_netcdf_result(result):
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode == 0, (
        f'dump_netcdf: gpumd exited {result.returncode}\nstdout:\n{result.stdout}\n'
        f'stderr:\n{result.stderr}')


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_appends_across_run_commands(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Two dump_netcdf commands writing the same file in one execution extend it, since the
    keyword does not propagate and each run needs its own command. The second run block repeats
    `ensemble`, which GPUMD requires before every run."""
    netcdf4 = pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf',
        run_in_lines=[
            ('dump_netcdf', [1, 'sed.nc', 'velocity']),
            ('run', BASE_N_STEPS),
            ('ensemble', 'nve'),
            ('dump_netcdf', [1, 'sed.nc', 'velocity']),
        ],
        expected_output_files=['sed.nc'],
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'sed.nc') as dataset:
        assert dataset.data_model == 'NETCDF3_64BIT_OFFSET'
        assert len(dataset.dimensions['frame']) == 2 * BASE_N_STEPS
        assert len(dataset.dimensions['atom']) == len(structure)
        assert dataset.variables['coordinates'].dtype == np.dtype('float32')
        assert dataset.variables['velocities'].dtype == np.dtype('float32')
        assert dataset.variables['type'].dimensions == ('frame', 'atom')
        assert dataset.variables['type'].shape == (2 * BASE_N_STEPS, len(structure))
        assert dataset.getncattr('gpumd_compression_level') == -1


@pytest.mark.filterwarnings('ignore:.*already contains files from an earlier calculation')
@pytest.mark.parametrize('position_mode', ['wrapped', 'unwrapped', 'both'])
@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_appends_across_executions(
        tmp_path, structure, model_path, model_type, gpumd_command, position_mode):
    """Rerunning gpumd in a directory that already holds the file extends it rather than replacing
    it, as dump_xyz does. The frames written the first time have to survive untouched, which is
    what separates appending from starting over."""
    netcdf4 = pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_rerun',
        run_in_lines=[('dump_netcdf', [1, 'rerun.nc', *POSITION_OPTIONS[position_mode],
                                     'velocity', 'precision', 'double'])],
        expected_output_files=['rerun.nc'])

    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)
    with netcdf4.Dataset(tmp_path / 'rerun.nc') as dataset:
        assert len(dataset.dimensions['frame']) == BASE_N_STEPS
        first_run = np.array(dataset.variables['coordinates'][:])

    # the same case again in the same directory, which rewrites run.in and model.xyz and leaves
    # the trajectory in place
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)
    with netcdf4.Dataset(tmp_path / 'rerun.nc') as dataset:
        assert len(dataset.dimensions['frame']) == 2 * BASE_N_STEPS, (
            'the second execution did not append to the existing file')
        both_runs = np.array(dataset.variables['coordinates'][:])
    np.testing.assert_array_equal(
        both_runs[:BASE_N_STEPS], first_run,
        err_msg='appending disturbed the frames written by the first execution')


@pytest.mark.filterwarnings('ignore:.*already contains files from an earlier calculation')
@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_appending_with_changed_quantities_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """A NetCDF layout is fixed when the file is created, so a rerun that asks for a different set
    of quantities cannot be appended. It has to stop with a message naming the file, since silently
    replacing the trajectory would lose the earlier one."""
    netcdf4 = pytest.importorskip('netCDF4')
    first = CommandIOCase(
        name='dump_netcdf_layout_first',
        run_in_lines=[('dump_netcdf', [1, 'layout.nc', 'velocity'])],
        expected_output_files=['layout.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, first)
    _check_netcdf_result(result)

    second = CommandIOCase(
        name='dump_netcdf_layout_second',
        run_in_lines=[('dump_netcdf', [1, 'layout.nc', 'velocity', 'force'])],
        expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, second)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'appending with a different quantity set should be refused'
    assert 'layout.nc' in output, output
    assert 'set of quantities' in output, output

    # the trajectory that was already there must still be intact
    with netcdf4.Dataset(tmp_path / 'layout.nc') as dataset:
        assert len(dataset.dimensions['frame']) == BASE_N_STEPS
        assert 'forces' not in dataset.variables


@io_models(_XYZ_NEUTRAL)
def test_dump_netcdf_existing_file_that_is_not_netcdf_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Appending means opening whatever is already there, so a file of that name that is not a
    NetCDF file at all has to be reported clearly rather than through a bare NetCDF error."""
    output_path = tmp_path / 'junk.nc'
    case = CommandIOCase(
        name='dump_netcdf_not_netcdf',
        run_in_lines=[('dump_netcdf', [1, 'junk.nc', 'velocity'])],
        expected_output_files=[])
    # written after the case is built but before the run, since run_command_io_case only writes
    # run.in and model.xyz
    output_path.write_bytes(b'an existing file that is not a NetCDF file')
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'a non-NetCDF file of that name should be refused'
    assert 'junk.nc' in output, output
    assert output_path.read_bytes() == b'an existing file that is not a NetCDF file', (
        'the file that could not be opened was modified')


@io_models(PARSER_MODELS)
def test_dump_netcdf_appending_to_a_file_without_recorded_quantities_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The quantities a file holds are compared through the gpumd_quantities attribute, and a
    file that does not carry it cannot be compared against at all. Such a file still opens, and
    still has every dimension and variable the append path looks up, so without an explicit check
    the run dies on a bare "NetCDF: Attribute not found" naming neither the file nor the remedy.

    The check has to sit at the comparison rather than where the file is opened, so that it does
    not preempt the more specific checks before it. The second half of this test is what pins that
    down: the same file with a different atom count must still report the atom count."""
    netcdf4 = pytest.importorskip('netCDF4')
    output_path = tmp_path / 'unrecorded.nc'
    case = CommandIOCase(
        name='dump_netcdf_unrecorded_quantities',
        run_in_lines=[('dump_netcdf', [1, 'unrecorded.nc', 'velocity'])],
        expected_output_files=['unrecorded.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    # everything else about the file still matches, so the run reaches the quantity comparison
    with netcdf4.Dataset(output_path, 'a') as dataset:
        dataset.delncattr('gpumd_quantities')
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'a file without recorded quantities should be refused'
    assert 'unrecorded.nc' in output, output
    assert 'does not record which quantities' in output, output

    # the same file read by a run with a different number of atoms: the earlier, more specific
    # check has to win, since claiming the quantities are unrecorded would describe the wrong
    # difference
    bigger = structure.repeat((2, 1, 1))
    result = run_command_io_case(
        tmp_path, bigger, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'a differing atom count should be refused'
    assert 'different number of atoms' in output, output


def _rewrite_with_a_per_atom_mass(netcdf4, path):
    """Copies a trajectory into a file whose mass variable is indexed by atom alone. NetCDF
    cannot change the shape of a variable in place, so the whole file is rebuilt, keeping the
    first frame of the mass. This is the one layout dump_netcdf cannot write itself, and so the
    only way to present it with a file it has to refuse."""
    scratch = path.with_suffix('.rewritten.nc')
    with netcdf4.Dataset(path) as source, \
            netcdf4.Dataset(scratch, 'w', format='NETCDF3_64BIT_OFFSET') as target:
        target.setncatts({name: source.getncattr(name) for name in source.ncattrs()})
        for name, dimension in source.dimensions.items():
            target.createDimension(name, None if dimension.isunlimited() else len(dimension))
        for name, variable in source.variables.items():
            per_atom_mass = name == 'mass'
            created = target.createVariable(
                name, variable.dtype, ('atom',) if per_atom_mass else variable.dimensions)
            created.setncatts({a: variable.getncattr(a) for a in variable.ncattrs()})
            created[:] = variable[0] if per_atom_mass else variable[:]
    scratch.replace(path)


@pytest.mark.filterwarnings('ignore:.*already contains files from an earlier calculation')
@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_appending_to_a_file_with_a_per_atom_mass_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The mass carries a frame dimension, so a file that stores one mass per atom has no room
    for the frames a run writes. Every other check passes on such a file -- the atom count, the
    precision, the group and the recorded quantities all match -- so without an explicit check
    the run would fail inside netcdf-c, naming neither the file nor the remedy."""
    netcdf4 = pytest.importorskip('netCDF4')
    output_path = tmp_path / 'per_atom_mass.nc'
    case = CommandIOCase(
        name='dump_netcdf_per_atom_mass',
        run_in_lines=[('dump_netcdf', [1, 'per_atom_mass.nc', 'mass'])],
        expected_output_files=['per_atom_mass.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)
    with netcdf4.Dataset(output_path) as dataset:
        assert dataset.variables['mass'].dimensions == ('frame', 'atom')

    _rewrite_with_a_per_atom_mass(netcdf4, output_path)
    with netcdf4.Dataset(output_path) as dataset:
        assert dataset.variables['mass'].dimensions == ('atom',)

    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'a file storing one mass per atom should be refused'
    assert 'per_atom_mass.nc' in output, output
    assert 'different mass layout' in output, output


@pytest.mark.parametrize('triclinic', [False, True])
@pytest.mark.parametrize('periodic_z', [False, True])
@pytest.mark.parametrize('position_mode', ['unwrapped', 'both'])
@pytest.mark.parametrize('precision, compression', [
    ('single', ['none']), ('double', ['deflate', 1])])
def test_dump_netcdf_position_crosses_boundaries(
        tmp_path, gpumd_command, triclinic, periodic_z, position_mode, precision, compression):
    """Check physical coordinates after crossings, cell rotation, grouping and appending."""
    netcdf4 = pytest.importorskip('netCDF4')
    cell = np.diag([20.0, 20.0, 20.0])
    if triclinic:
        cell[1, 0] = 3.0
        cell[2, :2] = [2.0, 4.0]
    atoms = Atoms('C3', cell=cell, pbc=[True, True, periodic_z],
                  scaled_positions=[[0.998, 0.35, 0.6], [0.6, 0.002, 0.4],
                                    [0.3, 0.6, 0.998]])
    if triclinic:
        atoms.rotate(17.0, 'y', center=(0.0, 0.0, 0.0), rotate_cell=True)
    cell = atoms.cell.array
    velocity = np.diag([0.004, -0.004, 0.004]) @ cell
    atoms.new_array('vel', velocity)
    options = ['velocity', 'precision', precision, 'compression'] + compression
    dumps = [
        ('dump_netcdf', [2, 'selected.nc', *POSITION_OPTIONS[position_mode]] + options),
        ('dump_netcdf', [2, 'group.nc', 'group', 0, 0, *POSITION_OPTIONS[position_mode]] + options),
        ('dump_netcdf', [2, 'default.nc'] + options),
    ]
    case = CommandIOCase(
        name='dump_netcdf_position_boundaries', skip_base_block=True,
        groupings=[[[0, 2], [1]]],
        run_in_lines=[('time_step', 1), ('ensemble', 'nve')] + dumps +
                     [('run', 6), ('ensemble', 'nve')] + dumps + [('run', 6)])
    result = run_command_io_case(
        tmp_path, atoms, MODELS_DIR / 'nep_C.txt', 'nep', gpumd_command, case)
    _check_netcdf_result(result)

    # AMBER uses the same lengths and angles in a standard cell orientation.
    # Use the serialized input values, since the model writer rounds coordinates and velocities.
    initial = read(tmp_path / 'model.xyz')
    cell = initial.cell.array
    velocity = initial.arrays['vel']
    restricted_cell = Cell.fromcellpar(initial.cell.cellpar()).array
    transform = np.linalg.inv(cell) @ restricted_cell
    expected = initial.positions[None, :, :] + np.arange(2, 13, 2)[:, None, None] * velocity
    fractional = expected @ np.linalg.inv(cell)
    fractional[:, :, atoms.pbc] %= 1.0
    wrapped = fractional @ restricted_cell
    unwrapped = expected @ transform
    tolerance = 2e-6 if precision == 'single' else 1e-8
    with netcdf4.Dataset(tmp_path / 'selected.nc') as full, \
            netcdf4.Dataset(tmp_path / 'group.nc') as group, \
            netcdf4.Dataset(tmp_path / 'default.nc') as default:
        coordinates = full.variables['coordinates']
        assert coordinates.shape == (6, 3, 3)
        assert coordinates.dtype == np.dtype('float32' if precision == 'single' else 'float64')
        np.testing.assert_allclose(coordinates[:], unwrapped if position_mode == 'unwrapped'
                                   else wrapped, rtol=0, atol=tolerance)
        np.testing.assert_allclose(default.variables['coordinates'][:], wrapped, rtol=0, atol=tolerance)
        assert 'position_mode' not in default.ncattrs()
        assert 'unwrapped_coordinates' not in default.variables
        np.testing.assert_allclose(full.variables['velocities'][:],
                                   np.broadcast_to(velocity @ transform * 1000, (6, 3, 3)),
                                   rtol=1e-7, atol=tolerance)
        for name in ('coordinates', 'velocities'):
            np.testing.assert_array_equal(group.variables[name][:], full.variables[name][:, [0, 2]])
        if position_mode == 'unwrapped':
            assert full.getncattr('position_mode') == group.getncattr('position_mode') == 'unwrapped'
            assert 'unwrapped_coordinates' not in full.variables
            assert 'unwrapped_coordinates' not in group.variables
        else:
            assert 'position_mode' not in full.ncattrs()
            np.testing.assert_allclose(full.variables['unwrapped_coordinates'][:], unwrapped,
                                       rtol=0, atol=tolerance)
            np.testing.assert_array_equal(group.variables['unwrapped_coordinates'][:],
                                          full.variables['unwrapped_coordinates'][:, [0, 2]])
        if compression[0] == 'deflate':
            assert coordinates.filters()['zlib']
            assert coordinates.filters()['complevel'] == 1


@pytest.mark.filterwarnings('ignore:.*already contains files from an earlier calculation')
@pytest.mark.parametrize('first_mode, second_mode', [
    ('wrapped', 'unwrapped'), ('unwrapped', 'wrapped'),
    ('both', 'unwrapped'), ('unwrapped', 'both'),
    ('wrapped', 'both'), ('both', 'wrapped')])
@io_models(PARSER_MODELS)
def test_dump_netcdf_appending_with_changed_position_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, first_mode, second_mode):
    """Coordinate meaning cannot change halfway through an existing trajectory."""
    netcdf4 = pytest.importorskip('netCDF4')
    def run_mode(mode):
        case = CommandIOCase(
            name='dump_netcdf_position_append',
            run_in_lines=[('dump_netcdf', [1, 'position.nc', *POSITION_OPTIONS[mode]])])
        return run_command_io_case(
            tmp_path, structure, model_path, model_type, gpumd_command, case)

    _check_netcdf_result(run_mode(first_mode))
    with netcdf4.Dataset(tmp_path / 'position.nc') as dataset:
        original = dataset.variables['coordinates'][:].copy()
    result = run_mode(second_mode)
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert 'Cannot append to position.nc' in output
    assert 'different position mode' in output or 'different set of quantities' in output
    with netcdf4.Dataset(tmp_path / 'position.nc') as dataset:
        np.testing.assert_array_equal(dataset.variables['coordinates'][:], original)


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_without_velocity(
        tmp_path, structure, model_path, model_type, gpumd_command):
    netcdf4 = pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_positions',
        run_in_lines=[('dump_netcdf', [1, 'positions.nc'])],
        expected_output_files=['positions.nc'],
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'positions.nc') as dataset:
        assert dataset.variables['coordinates'].dtype == np.dtype('float32')
        assert 'velocities' not in dataset.variables


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_group_double_deflate(
        tmp_path, structure, model_path, model_type, gpumd_command):
    netcdf4 = pytest.importorskip('netCDF4')
    half = len(structure) // 2
    expected_group_size = len(structure) - half
    case = CommandIOCase(
        name='dump_netcdf_group',
        run_in_lines=[('dump_netcdf', [
            1, 'group.nc', 'group', 0, 1, 'velocity',
            'precision', 'double', 'compression', 'deflate', 1,
        ])],
        expected_output_files=['group.nc'],
        n_groups=2,
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'group.nc') as dataset:
        coordinates = dataset.variables['coordinates']
        velocities = dataset.variables['velocities']
        assert dataset.data_model == 'NETCDF4'
        assert len(dataset.dimensions['frame']) == BASE_N_STEPS
        assert len(dataset.dimensions['atom']) == expected_group_size
        assert coordinates.dtype == np.dtype('float64')
        assert velocities.dtype == np.dtype('float64')
        assert coordinates.filters()['zlib']
        assert coordinates.filters()['complevel'] == 1
        assert velocities.filters()['zlib']
        assert dataset.getncattr('gpumd_grouping_method') == 0
        assert dataset.getncattr('gpumd_group_id') == 1


@io_models(ALL_MODELS)
def test_dump_netcdf_group_mass_is_the_mass_of_the_selected_atoms(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """With a group selected the mass is gathered on the device, like every other per-frame
    quantity, rather than picked out on the host. The values therefore have to be the masses of
    exactly the atoms of that group, in the order the group lists them, which is what comparing
    against a whole-system dump of the same run pins down."""
    netcdf4 = pytest.importorskip('netCDF4')
    half = len(structure) // 2
    case = CommandIOCase(
        name='dump_netcdf_group_mass',
        run_in_lines=[
            ('dump_netcdf', [1, 'group_mass.nc', 'group', 0, 1, 'mass', 'precision', 'double']),
            ('dump_netcdf', [1, 'all_mass.nc', 'mass', 'precision', 'double']),
        ],
        expected_output_files=['group_mass.nc', 'all_mass.nc'],
        n_groups=2,
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'group_mass.nc') as dataset:
        assert dataset.variables['mass'].dimensions == ('frame', 'atom')
        group_mass = np.array(dataset.variables['mass'][:])
    with netcdf4.Dataset(tmp_path / 'all_mass.nc') as dataset:
        whole_mass = np.array(dataset.variables['mass'][:])

    assert group_mass.shape == (BASE_N_STEPS, len(structure) - half)
    np.testing.assert_array_equal(group_mass, whole_mass[:, half:])


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_multiple_groups_in_one_run(
        tmp_path, structure, model_path, model_type, gpumd_command):
    netcdf4 = pytest.importorskip('netCDF4')
    half = len(structure) // 2
    group_sizes = (half, len(structure) - half)
    filenames = ('group_0.nc', 'group_1.nc')
    intervals = (1, 2)
    case = CommandIOCase(
        name='dump_netcdf_multiple_groups',
        run_in_lines=[
            ('dump_netcdf', [intervals[0], filenames[0], 'group', 0, 0, 'velocity']),
            ('dump_netcdf', [intervals[1], filenames[1], 'group', 0, 1, 'velocity']),
        ],
        expected_output_files=list(filenames),
        n_groups=2,
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    trajectories = []
    for group_id, (filename, group_size, interval) in enumerate(
            zip(filenames, group_sizes, intervals)):
        with netcdf4.Dataset(tmp_path / filename) as dataset:
            assert len(dataset.dimensions['frame']) == BASE_N_STEPS // interval
            assert len(dataset.dimensions['atom']) == group_size
            assert dataset.getncattr('gpumd_grouping_method') == 0
            assert dataset.getncattr('gpumd_group_id') == group_id
            assert 'velocities' in dataset.variables
            trajectories.append(dataset.variables['time'][:])

    np.testing.assert_allclose(
        trajectories[0][intervals[1] - 1::intervals[1]], trajectories[1])


@io_models(ALL_MODELS)
def test_dump_netcdf_group_agrees_with_the_whole_system(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """Grouped output is gathered on the device, so that only the group's values cross to the host,
    while whole-system output is copied as it stands. That makes them two code paths through the
    same packing, and this is what pins them together.

    Both files come from one run, so they describe the same trajectory: the group file has to equal
    the rows of the whole-system file belonging to that group, exactly rather than approximately,
    since it is the same arithmetic on the same values. A gather that mis-indexes, or a stride
    confusion between the system size and the group size, shows up here as wrong values while
    every file still parses."""
    netcdf4 = pytest.importorskip('netCDF4')
    half = len(structure) // 2
    quantities = ['velocity', 'force', 'virial']
    case = CommandIOCase(
        name='dump_netcdf_group_vs_whole',
        run_in_lines=[
            # group 1, not group 0: group 0 holds the first half of the atoms, so a gather that
            # ignored the index list entirely would still produce the right answer for it
            ('dump_netcdf', [1, 'group.nc', 'group', 0, 1] + quantities
             + ['precision', 'double']),
            ('dump_netcdf', [1, 'whole.nc'] + quantities + ['precision', 'double']),
        ],
        expected_output_files=['group.nc', 'whole.nc'], n_groups=2)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'group.nc') as group, \
            netcdf4.Dataset(tmp_path / 'whole.nc') as whole:
        # group 1 of the two-group model holds the atoms from `half` onwards
        expected_size = len(structure) - half
        assert len(group.dimensions['atom']) == expected_size
        assert len(whole.dimensions['atom']) == len(structure)
        for name in ('type', 'coordinates', 'velocities', 'forces', 'virial'):
            gathered = np.array(group.variables[name][:])
            complete = np.array(whole.variables[name][:])
            assert gathered.shape[1] == expected_size, name
            np.testing.assert_array_equal(
                gathered, complete[:, half:],
                err_msg=f'{name} gathered for the group differs from the whole-system rows')


@io_models(PARSER_MODELS)
def test_dump_netcdf_rejects_duplicate_filename_in_one_run(
        tmp_path, structure, model_path, model_type, gpumd_command):
    pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_duplicate_filename',
        run_in_lines=[
            ('dump_netcdf', [1, 'duplicate.nc', 'group', 0, 0, 'velocity']),
            ('dump_netcdf', [1, 'duplicate.nc', 'group', 0, 1, 'velocity']),
        ],
        n_groups=2,
    )
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0
    assert 'dump_netcdf filenames must be unique within one run.' in output


@io_models(ALL_MODELS)
def test_dump_netcdf_rotates_general_cell(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """AMBER NetCDF stores only cell lengths and angles, so a general GPUMD cell is written in a
    restricted orientation and everything directional has to be rotated with it. Positions,
    velocities, forces and unwrapped positions follow as vectors, the per-atom virial and the BEC
    as rank-2 tensors.

    The dump_xyz file written by the same run is the reference, so the two describe the same
    trajectory and the rotation is the only thing between them. Getting the tensor rule wrong --
    rotating one-sidedly, or transposing -- is silent otherwise, since the values stay the same
    size and the file still reads back."""
    netcdf4 = pytest.importorskip('netCDF4')
    rotated_structure = structure.copy()
    general_cell = rotated_structure.cell.array.copy()
    general_cell[0] += 0.05 * general_cell[2]
    rotated_structure.set_cell(general_cell, scale_atoms=True)
    rotated_structure.rotate(17.0, 'y', center=(0.0, 0.0, 0.0), rotate_cell=True)

    quantities = ['velocity', 'force', 'unwrapped_position', 'virial']
    if model_type != 'nep':
        quantities.append('bec')
    case = CommandIOCase(
        name='dump_netcdf_general_cell',
        run_in_lines=[
            ('dump_xyz', [1, 'reference.xyz'] + quantities + ['precision', 'double']),
            ('dump_netcdf', [1, 'general-cell.nc'] + quantities + ['precision', 'double']),
        ],
        expected_output_files=['reference.xyz', 'general-cell.nc'],
    )
    result = run_command_io_case(
        tmp_path, rotated_structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    reference = read(tmp_path / 'reference.xyz', index=0)
    netcdf_values = {}
    with netcdf4.Dataset(tmp_path / 'general-cell.nc') as dataset:
        lengths = dataset.variables['cell_lengths'][0]
        angles = dataset.variables['cell_angles'][0]
        netcdf_cell = Cell.fromcellpar(np.concatenate((lengths, angles))).array
        for name in ('coordinates', 'velocities', 'forces', 'unwrapped_coordinates', 'virial'):
            netcdf_values[name] = np.array(dataset.variables[name][0])
        if 'bec' in quantities:
            netcdf_values['bec'] = np.array(dataset.variables['bec'][0])

    reference_cell = reference.cell.array
    # v_netcdf = v_reference @ rotation_transpose, so the rotation itself is its transpose
    rotation_transpose = np.linalg.solve(reference_cell, netcdf_cell)
    rotation = rotation_transpose.T
    assert not np.allclose(reference_cell, netcdf_cell)
    assert not np.allclose(angles, (90.0, 90.0, 90.0))
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1.0e-10)

    vectors = [
        ('coordinates', reference.positions, 1.0, 1.0e-6),
        # dump_xyz writes velocities in A/fs and NetCDF in A/ps
        ('velocities', reference.arrays['vel'], 1000.0, 1.0e-5),
        # dump_xyz writes forces in eV/A, the AMBER convention specifies kcal/mol/A
        ('forces', reference.get_forces(), EV_TO_KCAL_PER_MOL, 1.0e-6),
        ('unwrapped_coordinates', reference.arrays['unwrapped_position'], 1.0, 1.0e-6),
    ]
    for name, reference_value, scale, tolerance in vectors:
        np.testing.assert_allclose(
            netcdf_values[name], reference_value @ rotation_transpose * scale, atol=tolerance,
            err_msg=f'{name} is not the reference rotated into the NetCDF cell')

    for name in ('virial', 'bec'):
        if name not in netcdf_values:
            continue
        reference_tensor = reference.arrays[name].reshape(-1, 3, 3)
        expected = np.einsum('ij,ajk,lk->ail', rotation, reference_tensor, rotation)
        assert not np.allclose(netcdf_values[name], reference_tensor, atol=1.0e-6), (
            f'{name} is unchanged by the rotation, so this comparison proves nothing')
        np.testing.assert_allclose(
            netcdf_values[name], expected, atol=1.0e-6,
            err_msg=f'{name} does not follow the cell as R T R^T')


# quantity keyword -> (variable, dimensions, units), as the documentation tabulates them. `bec`
# is left out because it needs a charge model, and is covered on its own below.
NETCDF_QUANTITY_LAYOUT = {
    'velocity': ('velocities', ('frame', 'atom', 'spatial'), 'angstrom/picosecond'),
    'force': ('forces', ('frame', 'atom', 'spatial'), 'kilocalorie/mole/angstrom'),
    'unwrapped_position': ('unwrapped_coordinates', ('frame', 'atom', 'spatial'), 'angstrom'),
    'potential': ('potential_energy', ('frame', 'atom'), 'eV'),
    'charge': ('charge', ('frame', 'atom'), 'e'),
    'virial': ('virial', ('frame', 'atom', 'spatial', 'spatial'), 'eV'),
    'mass': ('mass', ('frame', 'atom'), 'amu'),
    'group_labels': ('group_labels', ('atom', 'grouping_method'), None),
}


@io_models(ALL_MODELS)
def test_dump_netcdf_quantity_layout(tmp_path, structure, model_path, model_type, gpumd_command):
    """Each quantity has to land in the variable, with the dimensions and units, that the
    documentation promises, since that layout is the whole interface to the file. The group
    labels are fixed by model.xyz and carry no frame dimension."""
    netcdf4 = pytest.importorskip('netCDF4')
    quantities = list(NETCDF_QUANTITY_LAYOUT)
    case = CommandIOCase(
        name='dump_netcdf_quantities',
        run_in_lines=[
            ('dump_netcdf', [1, 'all.nc'] + quantities + ['precision', 'double']),
            # the same set in the opposite order, to pin down that neither the file layout nor
            # the recorded quantity list follows the order the arguments came in
            ('dump_netcdf', [1, 'reversed.nc'] + quantities[::-1] + ['precision', 'double']),
        ],
        expected_output_files=['all.nc', 'reversed.nc'], n_groups=2)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'all.nc') as dataset:
        for quantity, (name, dimensions, units) in NETCDF_QUANTITY_LAYOUT.items():
            assert name in dataset.variables, f'{quantity} did not produce a {name} variable'
            variable = dataset.variables[name]
            assert variable.dimensions == dimensions, quantity
            expected_dtype = np.dtype('int32') if units is None else np.dtype('float64')
            assert variable.dtype == expected_dtype, quantity
            if units is None:
                assert not hasattr(variable, 'units'), quantity
            else:
                assert variable.units == units, quantity
        assert len(dataset.dimensions['grouping_method']) == 1
        assert len(dataset.dimensions['atom']) == len(structure)
        recorded = dataset.getncattr('gpumd_quantities')
        assert sorted(recorded.split()) == sorted(quantities)

    with netcdf4.Dataset(tmp_path / 'reversed.nc') as dataset:
        assert dataset.getncattr('gpumd_quantities') == recorded


def test_dump_netcdf_mass_follows_the_species_of_a_site(tmp_path, gpumd_command):
    """A Monte Carlo trial changes the species of a site, and with it the mass, so the mass has
    to be recorded per frame next to the type. Pinned to BaTiO3 with a plain NEP model rather
    than swept over the structure/model matrix, since the mc keyword needs more than one species
    and accepts only NEP models. The cell is repeated because mc refuses a box shorter than twice
    the radial cutoff of the model, and the MC temperature is far above anything physical on
    purpose, so that every trial is accepted and the masses are certain to move within the few
    steps this suite runs."""
    netcdf4 = pytest.importorskip('netCDF4')
    structure = make_bulk_perovskite().repeat((2, 2, 2))
    case = CommandIOCase(
        name='dump_netcdf_mc_mass',
        run_in_lines=[
            ('mc', ['canonical', 1, 20, 10000000, 10000000]),
            ('dump_netcdf', [1, 'mc.nc', 'mass', 'precision', 'double']),
        ],
        expected_output_files=['mc.nc'])
    result = run_command_io_case(
        tmp_path, structure, MODELS_DIR / 'nep_BaTiO3.txt', 'nep', gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'mc.nc') as dataset:
        assert dataset.variables['mass'].dimensions == ('frame', 'atom')
        mass = np.array(dataset.variables['mass'][:])
        types = np.array(dataset.variables['type'][:])
    assert mass.shape == (BASE_N_STEPS, len(structure))

    assert not np.array_equal(types[0], types[-1]), (
        'no trial was accepted, so this case would pass whatever the mass variable held')
    assert not np.array_equal(mass[0], mass[-1]), (
        'the types moved while the masses did not, so the mass is not written per frame')

    # Every site of a given type carries the mass of that type in every frame, which is what
    # makes a frame self-consistent. The map is read off the first frame, where the types and
    # the masses both come straight from model.xyz.
    mass_of_type = {int(t): mass[0][types[0] == t][0] for t in np.unique(types[0])}
    for frame in range(mass.shape[0]):
        expected = np.array([mass_of_type[int(t)] for t in types[frame]])
        np.testing.assert_array_equal(
            mass[frame], expected,
            err_msg=f'frame {frame}: the mass and the type of a site disagree')

    # A canonical trial permutes the species, so the composition, and with it the multiset of
    # masses, is the same in every frame.
    for frame in range(mass.shape[0]):
        np.testing.assert_array_equal(
            np.sort(mass[frame]), np.sort(mass[0]),
            err_msg=f'frame {frame}: the canonical ensemble did not conserve the composition')


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_writes_only_the_requested_quantities(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """A quantity that was not asked for must not be in the file at all."""
    netcdf4 = pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_one_quantity',
        run_in_lines=[('dump_netcdf', [1, 'force.nc', 'force'])],
        expected_output_files=['force.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'force.nc') as dataset:
        assert 'forces' in dataset.variables
        # the positions and types are unconditional, everything else follows the arguments
        assert set(dataset.variables) == {
            'spatial', 'cell_spatial', 'cell_angular', 'time', 'cell_lengths', 'cell_angles',
            'type', 'coordinates', 'forces'}
        assert 'grouping_method' not in dataset.dimensions
        assert dataset.getncattr('gpumd_quantities') == 'force'


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_is_readable_by_mdanalysis(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The file declares Conventions=AMBER, so readers that believe it are entitled to AMBER units
    for the variables AMBER defines. MDAnalysis enforces that in NCDFReader.__init__ and raises
    rather than converting, so a single mislabelled variable makes the whole trajectory
    unopenable, positions included -- not merely the quantity in question unreadable.

    `force` is the variable that has to be converted, since GPUMD works in eV/A and the convention
    specifies kcal/mol/A. This asks for the AMBER-defined quantities together, so relabelling any
    of them is caught here."""
    mda = pytest.importorskip('MDAnalysis')
    pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_mdanalysis',
        run_in_lines=[('dump_netcdf', [1, 'amber.nc', 'velocity', 'force'])],
        expected_output_files=['amber.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    universe = mda.Universe(str(tmp_path / 'amber.nc'), format='NCDF')
    assert len(universe.atoms) == len(structure)
    assert len(universe.trajectory) == BASE_N_STEPS
    frame = universe.trajectory[0]
    assert frame.has_forces, 'MDAnalysis did not expose the forces'
    assert np.all(np.isfinite(frame.forces))
    assert np.all(np.isfinite(frame.positions))
    # kcal/(mol*Angstrom) is MDAnalysis's own base force unit, so it passes the values through
    # unchanged; the numeric value of the conversion is pinned by the general-cell test above
    assert universe.trajectory.units['force'] == 'kcal/(mol*Angstrom)'
    assert np.max(np.abs(frame.forces)) > 0


@io_models(CHARGE_MODELS)
def test_dump_netcdf_bec(tmp_path, structure, model_path, model_type, gpumd_command):
    """BEC is a rank-2 tensor per atom and needs a charge model, so it is checked apart from the
    other quantities."""
    netcdf4 = pytest.importorskip('netCDF4')
    case = CommandIOCase(
        name='dump_netcdf_bec',
        run_in_lines=[('dump_netcdf', [1, 'bec.nc', 'bec', 'precision', 'double'])],
        expected_output_files=['bec.nc'])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)

    with netcdf4.Dataset(tmp_path / 'bec.nc') as dataset:
        variable = dataset.variables['bec']
        assert variable.dimensions == ('frame', 'atom', 'spatial', 'spatial')
        assert variable.units == 'e'
        assert variable.shape == (BASE_N_STEPS, len(structure), 3, 3)
        assert np.all(np.isfinite(np.array(variable[0])))


@io_models(NEUTRAL_MODELS)
def test_dump_netcdf_bec_without_a_charge_model_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """BEC is only defined for a qNEP model trained against it, so asking for it otherwise has to
    be refused rather than writing zeros."""
    case = CommandIOCase(
        name='dump_netcdf_bec_no_charge_model',
        run_in_lines=[('dump_netcdf', [1, 'bec.nc', 'bec'])],
        expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'bec without a charge model should be refused'
    assert 'BEC' in output, output


@io_models(_XYZ_NEUTRAL)
def test_dump_netcdf_group_labels_without_a_grouping_method_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """With no grouping method the grouping_method dimension would have length zero, which
    NC_UNLIMITED makes indistinguishable from an unlimited dimension, the same trap the
    empty-group check guards against."""
    case = CommandIOCase(
        name='dump_netcdf_group_labels_no_groups',
        run_in_lines=[('dump_netcdf', [1, 'labels.nc', 'group_labels'])],
        expected_output_files=[], n_groups=0)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'group_labels without a grouping method should be refused'
    assert 'grouping method' in output, output


def _netcdf_per_atom_virial(directory, structure, model_path, model_type, gpumd_command, kspace):
    """Runs one qNEP single point with the given reciprocal-space method and returns the per-atom
    virial from the NetCDF file as an (natoms, 9) array."""
    netcdf4 = pytest.importorskip('netCDF4')
    directory.mkdir()
    case = CommandIOCase(
        name=f'dump_netcdf_virial_{kspace}',
        prelude_lines=[('kspace', kspace)],
        run_in_lines=[('dump_netcdf', [1, 'virial.nc', 'virial', 'precision', 'double'])],
        expected_output_files=['virial.nc'])
    result = run_command_io_case(
        directory, structure, model_path, model_type, gpumd_command, case)
    _check_netcdf_result(result)
    with netcdf4.Dataset(directory / 'virial.nc') as dataset:
        return np.array(dataset.variables['virial'][0]).reshape(len(structure), 9)


@io_models(CHARGE_MODELS)
def test_dump_netcdf_per_atom_virial_agrees_between_pppm_and_ewald(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """The dump_netcdf counterpart of the dump_xyz test above, guarding the same scan in
    check_need_peratom_virial in utilities/read_file.cu, which now has to recognize dump_netcdf
    lines as well as dump_xyz ones.

    The flag it sets gates only the PPPM reciprocal-space contribution, so the two methods have to
    be compared against each other: with dump_netcdf missing from the scan, the PPPM virial
    silently loses its k-space part while Ewald keeps it, and the file still looks perfectly
    well-formed."""

    pppm = _netcdf_per_atom_virial(
        tmp_path / 'pppm', structure, model_path, model_type, gpumd_command, 'pppm')
    ewald = _netcdf_per_atom_virial(
        tmp_path / 'ewald', structure, model_path, model_type, gpumd_command, 'ewald')

    assert pppm.shape == ewald.shape == (len(structure), 9)
    assert np.max(np.abs(ewald)) > 0, 'the reference virial is identically zero, nothing to compare'
    np.testing.assert_allclose(pppm, ewald, rtol=1e-2, atol=5e-3)


INVALID_DUMP_NETCDF_ARGUMENTS = [
    ([1, 'f.nc', 'unwrapped_position', 'unwrapped_position_only'], 'mutually exclusive'),
    ([1, 'f.nc', 'unwrapped_position_only', 'unwrapped_position'], 'mutually exclusive'),
    ([1, 'f.nc', 'unwrapped_position_only', 'unwrapped_position_only'], 'more than once'),
    ([1, 'f.nc', 'position', 'wrapped'], 'Unrecognized argument'),
    ([1, 'f.nc', 'position', 'unwrapped'], 'Unrecognized argument'),
    ([1, 'f.nc', 'position', 'both'], 'Unrecognized argument'),
    ([1, 'f.nc', 'velocities'], 'Unrecognized argument'),
    ([1, 'f.nc', 'force', 'force'], 'more than once'),
    ([1, 'f.nc', 'group', 0, 0, 'group', 0, 0], 'more than once'),
    ([1, 'f.nc', 'velocity', 'velocity'], 'more than once'),
    ([1, 'f.nc', 'precision', 'double', 'precision', 'single'], 'more than once'),
    ([1, 'f.nc', 'compression', 'none', 'compression', 'none'], 'more than once'),
    ([1, 'f.nc', 'precision', 'triple'], 'Invalid precision'),
    # the old syntax used -1 to mean the whole system, which is now spelled by omitting the option
    ([1, 'f.nc', 'group', -1, 0], 'Grouping method'),
    ([1, 'f.nc', 'group', 0], 'Not enough arguments'),
    ([1, 'f.nc', 'compression', 'deflate'], 'deflate level is required'),
    ([1, 'f.nc', 'compression', 'deflate', 10], 'between 0 and 9'),
    ([1, 'f.nc', 'compression', 'gzip'], "'none' or 'deflate"),
    ([1], 'at least 2 parameters'),
    ([0, 'f.nc'], 'dump interval'),
]


@pytest.mark.parametrize('args, expected_message', INVALID_DUMP_NETCDF_ARGUMENTS)
@io_models(_XYZ_NEUTRAL)
def test_invalid_dump_netcdf_arguments_are_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command, args, expected_message):
    """The dump_xyz rejection table applied to dump_netcdf. As there, the asserted substring
    matters as much as the exit code, since a test that passes because gpumd died for an unrelated
    reason is worse than no test."""
    case = CommandIOCase(
        name='dump_netcdf_invalid', run_in_lines=[('dump_netcdf', args)],
        expected_output_files=[], n_groups=1)
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, f'dump_netcdf {args} unexpectedly succeeded'
    assert expected_message in output, (
        f'dump_netcdf {args} did not report {expected_message!r}\nstdout:\n{result.stdout}')


@io_models(_XYZ_NEUTRAL)
def test_dump_netcdf_old_positional_form_is_rejected(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """An input file written for the old positional form must be told what to write instead.

    Without the check this is not silent, but it is misleading: removing it and rerunning this
    case reports "dump interval should > 0", because the old grouping method is read as the
    interval. A positive grouping method fares no better, as the old group id then becomes the
    file name and the old interval an unrecognized argument. The point of the check is the
    message, so the message is what is asserted."""
    case = CommandIOCase(
        name='dump_netcdf_old_form',
        run_in_lines=[('dump_netcdf', [-1, 0, 1, 1, 'movie.nc'])],
        expected_output_files=[])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'the old positional form should be refused'
    assert 'no longer takes' in output, output
    assert 'dump_netcdf <interval> <filename>' in output, output


@io_models(REPRESENTATIVE_MODELS)
def test_dump_netcdf_rejects_an_empty_group(
        tmp_path, structure, model_path, model_type, gpumd_command):
    """An empty group must be refused rather than written, and this is the case where leaving the
    check out would be silent rather than loud. NC_UNLIMITED is 0, so defining the atom dimension
    with a length of zero does not fail. Removing the check and rerunning this case confirms both
    halves of that: with `compression deflate 1` gpumd exits 0 and writes a NETCDF4 file whose
    `atom` dimension is a second unlimited dimension of length zero and whose coordinates have
    shape (frames, 0, 3), and without compression the run gets as far as the first frame before
    dying with "NC_UNLIMITED size already in use", because the classic format allows only one
    unlimited dimension. parse_group checks the bounds but not the size, so dump_netcdf checks
    after calling it.

    The grouping puts every atom in group 1, which leaves group 0 of the same grouping method
    empty while keeping it in bounds -- GPUMD takes the number of groups from the largest label
    it sees."""
    case = CommandIOCase(
        name='dump_netcdf_empty_group',
        run_in_lines=[('dump_netcdf', [1, 'empty.nc', 'group', 0, 0])],
        expected_output_files=[],
        groupings=[[[], list(range(len(structure)))]])
    result = run_command_io_case(
        tmp_path, structure, model_path, model_type, gpumd_command, case)
    output = result.stdout + result.stderr
    _skip_without_netcdf(output)
    assert result.returncode != 0, 'an empty group should be refused'
    assert 'cannot output an empty group' in output, output
    assert not (tmp_path / 'empty.nc').exists(), 'a file was written for an empty group'


@io_models((('bulk_perovskite', 'qnep_mode1'), ('bulk_water', 'qnep_mode2')))
def test_dump_observer(tmp_path, structure, model_path, model_type, gpumd_command):
    """Exercise averaged dynamics and per-model observer output with charge models."""
    average = CommandIOCase(
        name='average',
        prelude_lines=[
            ('potential', str(model_path)),
            ('potential', str(model_path)),
            ('potential_mode', 'average'),
        ],
        expected_output_files=['thermo.out'],
        parse_check=_check_thermo_format,
    )
    observer = CommandIOCase(
        name='dump_observer',
        run_in_lines=[('dump_observer', [1, 1, 1, 1, str(model_path)])],
        expected_output_files=['observer0.out', 'observer1.out'],
        parse_check=_check_thermo_format,
    )
    for case in (average, observer):
        directory = tmp_path / case.name
        directory.mkdir()
        run_and_check(directory, structure, model_path, model_type, gpumd_command, case)


_SPIN_GPUMD = Path(os.environ.get('GPUMD_COMMAND', Path(__file__).parents[2] / 'src/gpumd')).resolve()

def _run_spin_restart(path, ensemble, steps, dt, spin_velocity):
    extra = ' spin_velocity' if spin_velocity else ''
    (path / 'run.in').write_text(
        f'potential nep.txt\ntime_step {dt}\nensemble {ensemble}\n'
        f'dump_xyz {steps} state.xyz precision double velocity spin{extra}\n'
        f'dump_restart {steps}\nrun {steps}\n')
    result = subprocess.run([str(_SPIN_GPUMD)], cwd=path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    state = read_spin_restart_frame(path / 'state.xyz')
    assert all(np.isfinite(value).all() for value in state.values())
    return state

@pytest.mark.parametrize('mode, kind', [
    ('tspin', 'nvt'), ('sib', 'npt'), ('glsd', 'npt'),
])
def test_spin_restart_preserves_physical_state(tmp_path, mode, kind):
    original = tmp_path / 'original'
    original.mkdir()
    (original / 'nep.txt').write_text(analytic_model(False))
    write_spin_restart_xyz(original / 'model.xyz', *spin_restart_structure((4, 4, 4)))
    prefix = (f'nvt_{mode} 300 350 100' if kind == 'nvt' else
              f'npt_{mode} temp 300 350 iso 0 .01 tperiod 100 pperiod 1000')
    options = {'tspin': 'mass_factor 1', 'sib': 'alpha .01', 'glsd': 'damping .01'}[mode]
    state = _run_spin_restart(original, f'{prefix} {options} seed 731', 3, .1, mode == 'tspin')
    checkpoint = read_spin_restart_frame(original / 'restart.xyz')
    keys = ['pos', 'vel', 'spin'] + (['spin_vel'] if mode == 'tspin' else [])
    for key in keys:
        np.testing.assert_allclose(checkpoint[key], state[key], rtol=0, atol=1e-14)
    header = (original / 'restart.xyz').read_text().splitlines()[1]
    assert not any(key in header for key in ('nhc_state=', 'mttk_state=', 'spin_glsd_', 'Time='))
    if mode != 'tspin':
        assert 'spin_vel:' not in header
    def cell(path):
        return np.fromstring(re.search(r'Lattice="([^"]+)"', path.read_text())[1], sep=' ')
    np.testing.assert_allclose(cell(original / 'restart.xyz'), cell(original / 'state.xyz'),
                               rtol=0, atol=1e-12)

    resumed = tmp_path / 'resumed'
    resumed.mkdir()
    shutil.copyfile(original / 'nep.txt', resumed / 'nep.txt')
    shutil.copyfile(original / 'restart.xyz', resumed / 'model.xyz')
    # A restart starts a new bath/protocol, so new targets, timestep and seed
    # are allowed without hidden configuration or clock restoration.
    _run_spin_restart(resumed, f'{prefix.replace("300 350", "250 300")} {options} seed 913',
        2, .2, mode == 'tspin')
    resumed_header = (resumed / 'state.xyz').read_text().splitlines()[1]
    assert float(re.search(r'Time=([^\s]+)', resumed_header)[1]) == pytest.approx(.4)
