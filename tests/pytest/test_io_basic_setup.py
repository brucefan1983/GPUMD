"""Command IO smoke tests (Tier 1): basic MD setup parameters.

Confirms each keyword runs without error (exit code 0) and produces thermo.out (proof actual MD
steps executed, not just a no-op parse). Does not validate physical correctness -- see
io_helpers.py's module docstring.

Use representative model/geometry pairs for setup commands. Dedicated
numerical tests and standard differential cases cover the full MD algorithms,
replication and reciprocal-space methods.
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import MODELS_DIR, make_bulk_C, make_bulk_perovskite
from io_helpers import BASE_N_STEPS, CommandIOCase, run_and_check, run_command_io_case
from io_model_cases import io_command_cases

pytestmark = pytest.mark.fast

_NPT_BER_PARAMS_SENTINEL = '__NPT_BER_AUTO__'

# add_spring writes one row every `output_stride_` steps (src/measure/add_spring.cuh), counting
# from step 0, so a BASE_N_STEPS run writes the multiples of the stride below BASE_N_STEPS.
_SPRING_OUTPUT_STRIDE = 100
_SPRING_COLUMNS = ('step', 'mode', 'Fx', 'Fy', 'Fz', 'Ftotal', 'energy')


def _check_spring_output(path):
    """Checks the spring force file: a comment header naming the seven columns, then one row of
    seven fields per output stride. The companion `.restart` file, which ghost_com saves at the
    end of a run, is covered by the existence check in run_and_check and not parsed here."""
    if path.suffix == '.restart':
        return

    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert lines, f'{path.name} is empty'

    header = lines[0]
    assert header.startswith('#'), f'{path.name} lacks a comment header: {header!r}'
    for column in _SPRING_COLUMNS:
        assert column in header, f'{path.name} header lacks the {column!r} column: {header!r}'

    rows = [line.split() for line in lines[1:]]
    assert [int(row[0]) for row in rows] == list(range(0, BASE_N_STEPS, _SPRING_OUTPUT_STRIDE)), \
        f'{path.name} does not hold one row per output stride: {rows}'
    for row in rows:
        assert len(row) == len(_SPRING_COLUMNS), f'{path.name} row has {len(row)} fields: {row}'
        for field in row:
            float(field)  # raises ValueError if the run wrote a field that is not a number


def _npt_ber_params(cell):
    """npt_ber's orthorhombic (Condition 2) and triclinic (Condition 3) parameter forms take a
    different number of values, and GPUMD requires the form to match the box's actual shape --
    see doc/gpumd/input_parameters/ensemble_standard.rst. bulk_C's cell is a triclinic
    representation of the diamond lattice; bulk_perovskite/bulk_water are orthorhombic."""
    off_diagonal = cell - np.diag(np.diag(cell))
    if np.allclose(off_diagonal, 0, atol=1e-6):
        return (300, 300, 100, 0, 0, 0, 100, 100, 100, 1000)
    return (300, 300, 100, 0, 0, 0, 0, 0, 0, 100, 100, 100, 100, 100, 100, 1000)


BASIC_SETUP_CASES = [
    CommandIOCase(name='ensemble_nvt_ber', ensemble='nvt_ber', ensemble_params=(300, 300, 100)),
    CommandIOCase(
        name='ensemble_npt_ber', ensemble='npt_ber', ensemble_params=_NPT_BER_PARAMS_SENTINEL),
    CommandIOCase(
        # GPUMD corrects velocities at step 0 and every 10 steps thereafter.
        name='velocity_force', n_groups=1, n_steps=11,
        run_in_lines=[('correct_velocity', 10), ('add_force', [0, 0, 0.01, 0, 0])]),
    CommandIOCase(
        name='add_spring', n_groups=1,
        run_in_lines=[('add_spring', ['ghost_com', 0, 0, 0, 0, 0, 'couple', 1.0, 0, 0, 0, 0])],
        # The file names carry the group method, the group ID, and the spring ID, all 0 here:
        # method 0 group 0 is the single group n_groups=1 writes, and spring ID 0 is the lowest
        # unused ID in a fresh run directory. See doc/gpumd/input_parameters/add_spring.rst.
        expected_output_files=['spring_gm0_g0_s0.out', 'spring_gm0_g0_s0.restart'],
        parse_check=_check_spring_output),
    CommandIOCase(name='change_box', run_in_lines=[('change_box', 0.01)]),
    CommandIOCase(
        # The general component form, which applies to any box shape. The legacy numeric form
        # applies only to an orthogonal box.
        name='deform', ensemble='npt_ber', ensemble_params=_NPT_BER_PARAMS_SENTINEL,
        run_in_lines=[('deform', ['xx', 1e-5])]),
    CommandIOCase(name='dftd3', run_in_lines=[('dftd3', ['pbe', 12, 6])]),
    CommandIOCase(
        name='move', ensemble='nvt_ber', ensemble_params=(300, 300, 100),
        # GPUMD refuses a moving group with no fixed group ("It is not allowed to have moving
        # group but no fixed group"), so this pairs `move` on group 1 with `fix` on group 0.
        run_in_lines=[('fix', 0), ('move', [0, 1, 0.0001, 0, 0])]),
    CommandIOCase(
        name='minimize', skip_base_block=True, expect_thermo=True,
        run_in_lines=[
            ('minimize', ['sd', -1, 10]),
            ('ensemble', 'nve'),
            ('dump_thermo', 1),
            ('run', 5),
        ]),
]


def _resolve_case(case, structure):
    if case.name == 'move':
        return replace(case, groupings=[[[0], [1], list(range(2, len(structure)))]])
    if case.ensemble_params == _NPT_BER_PARAMS_SENTINEL:
        return replace(case, ensemble_params=_npt_ber_params(np.array(structure.cell)))
    return case


# Keep both cell shapes for cell operations, both charge models for
# model-specific setup, and one representative input for generic controls.
_C = ('bulk_C', 'nep')
_BTO = ('bulk_perovskite', 'nep')
_Q1 = ('bulk_perovskite', 'qnep_mode1')
_Q2 = ('bulk_perovskite', 'qnep_mode2')
_SETUP_MODELS = {
    'ensemble_nvt_ber': (_C, ('bulk_water', 'qnep_mode1')),
    'ensemble_npt_ber': (_C, _Q2),
    'velocity_force': (_BTO,),
    'add_spring': (_BTO,),
    'change_box': (_C, _BTO),
    'deform': (_C, _Q2),
    'dftd3': (_C, _Q1, _Q2),
    'move': (_BTO,),
    'minimize': (_C, _Q1, _Q2),
}


@io_command_cases(BASIC_SETUP_CASES, lambda case: _SETUP_MODELS[case.name])
def test_command_io(tmp_path, structure, structure_name, model_path, model_type, gpumd_command,
                     case):
    if case.name == 'change_box' and structure_name == 'bulk_C':
        # Its zero diagonal box components allow shear but not nonzero diagonal increments.
        case = replace(case, run_in_lines=[('change_box', [0, 0, 0, 0, 0, 0.01])])
    case = _resolve_case(case, structure)
    run_and_check(tmp_path, structure, model_path, model_type, gpumd_command, case)
    if case.name == 'move':
        thermo = np.loadtxt(tmp_path / 'thermo.out')
        assert thermo.shape == (5, 18)
        assert np.isfinite(thermo).all()


# The legacy numeric deform form sets box lengths, which are defined only for an orthogonal box,
# so GPUMD accepts it for bulk_perovskite and refuses it for bulk_C's triclinic cell.
_DEFORM_LEGACY_CASES = [
    ('orthogonal', make_bulk_perovskite, 'nep_BaTiO3.txt', None),
    ('triclinic', make_bulk_C, 'nep_C.txt',
     'The legacy deform format only supports orthogonal boxes'),
]


@pytest.mark.parametrize(
    'builder, model_file, expected_message', [case[1:] for case in _DEFORM_LEGACY_CASES],
    ids=[case[0] for case in _DEFORM_LEGACY_CASES])
def test_deform_legacy_format_requires_an_orthogonal_box(
        tmp_path, gpumd_command, builder, model_file, expected_message):
    structure = builder()
    model_path = MODELS_DIR / model_file
    case = CommandIOCase(
        name='deform_legacy', ensemble='npt_ber',
        ensemble_params=_npt_ber_params(np.array(structure.cell)),
        run_in_lines=[('deform', [1e-5, 0, 0, 1, 0, 0])])
    result = run_command_io_case(
        tmp_path, structure, model_path, 'nep', gpumd_command, case)
    output = result.stdout + result.stderr

    if expected_message is None:
        assert result.returncode == 0, f'the legacy deform form failed\n{output}'
        assert (tmp_path / 'thermo.out').exists(), 'thermo.out was not produced'
    else:
        assert result.returncode != 0, 'the legacy deform form was accepted on a triclinic box'
        assert expected_message in output, f'did not report {expected_message!r}\n{output}'


@pytest.mark.parametrize('variable', [False, True], ids=['fixed-magnitude', 'variable-magnitude'])
def test_spin_minimize(tmp_path, gpumd_command, variable):
    import math
    from spin_analytic_model import analytic_model, structure
    from validate_spin_fire_runtime import check_run, norm, read_frame, run_case

    if variable:
        case, result = run_case(tmp_path, 'variable_onsite', analytic_model(True), structure(),
                                'minimize spin_fire 1e-6 3000 1\n')
        record, state = check_run(case, result, 1e-6)
        assert max(map(norm, state['spin'])) < 6e-6
        initial = read_frame(case / 'model.xyz')['spin']
        assert abs(record['initial_energy'] - sum(math.tanh(.1 * norm(s)**2) for s in initial)) < 2e-7
    else:
        case, result = run_case(tmp_path, 'fixed_radial', analytic_model(True), structure(),
                                'minimize spin_fire 1e-7 10 0\nminimize spin_fire 1e-7 10 0\n')
        record, state = check_run(case, result, 1e-7)
        assert record['steps'] == 0
        assert max(map(norm, state['mforce'])) > .1


def test_spin_minimize_joint_cell(tmp_path, gpumd_command):
    """Compare a joint spin/atom/cell FIRE step with the dumped force and virial."""
    import re
    from spin_analytic_model import REFERENCE_MODEL, structure
    from validate_spin_fire_runtime import norm, polar_step, read_frame, run_case

    potential = REFERENCE_MODEL.read_text()
    skew = structure().replace('20 0 0 0 20 0 0 0 20', '20 0 0 2 20 0 0 1 20')
    case, result = run_case(tmp_path, 'reference', potential, skew, '')
    assert result.returncode == 0, result.stdout + result.stderr
    ref = read_frame(case / 'state.xyz')
    h = [[20., 2., 0.], [0., 20., 1.], [0., 0., 20.]]
    w = [sum(row[k] for row in ref['virial']) for k in range(9)]
    strain = [[.01 * w[3*j+i] / 400 for j in range(3)] for i in range(3)]
    assert norm([v for row in strain for v in row]) < .01
    assert 1e-10 < max(map(norm, ref['forces'])) < 10
    assert max(map(norm, ref['mforce'])) < 10
    case, result = run_case(tmp_path, 'joint', potential, skew, 'minimize spin_fire 1e-14 1 1 0 1\n')
    assert result.returncode == 0, result.stdout + result.stderr
    final = read_frame(case / 'state.xyz')
    errors = {'position': 0., 'spin': 0., 'cell': 0.}
    for p, f, s, g, q, t in zip(ref['unwrapped_position'], ref['forces'], ref['spin'],
                                  ref['mforce'], final['unwrapped_position'], final['spin']):
        expected = [p[i] + .01*f[i] + sum(strain[i][j]*p[j] for j in range(3)) for i in range(3)]
        errors['position'] = max(errors['position'], max(abs(x-y) for x,y in zip(expected,q)))
        errors['spin'] = max(errors['spin'], max(abs(a-b) for a,b in zip(polar_step(s,g,.1),t)))
    cell = list(map(float, re.search(r'Lattice="([^"]+)"',
                                     (case / 'state.xyz').read_text())[1].split()))
    errors['cell'] = max(abs(cell[3*j+i] - h[i][j] - sum(strain[i][k]*h[k][j] for k in range(3)))
                         for i in range(3) for j in range(3))
    assert max(errors.values()) < 1e-8, errors


def test_lattice_fire(tmp_path, gpumd_command):
    """Ordinary lattice FIRE must not require a magnetic potential."""
    from conftest import STRUCTURES_DIR
    from validate_spin_fire_runtime import run_case
    _, result = run_case(tmp_path, 'lattice_fire', (MODELS_DIR / 'nep_C.txt').read_text(),
                         (STRUCTURES_DIR / 'C-nat16-rattled.xyz').read_text(),
                         'minimize fire 1e-3 20\n', dump=False, single_gpu=True)
    assert result.returncode == 0, result.stdout + result.stderr
