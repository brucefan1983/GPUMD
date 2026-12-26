"""GPUMD run.in parser boundary and malformed-number checks."""

import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, REPO_ROOT, assert_rejected_input


def _unknown_keyword_input(token_count):
    # Count the command keyword itself as one token.
    args = ' '.join(f'a{i:02d}' for i in range(1, token_count))
    return POTENTIAL + f'unknown_{token_count} {args}\n\n'


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            POTENTIAL + 'ensemble nve\n'
            'run 2trailing\n'
            '\n',
            'number of steps should be an integer.',
            id='parser_invalid_integer_tail',
        ),
        pytest.param(
            POTENTIAL + 'time_step 0.2fs\n'
            '\n',
            'time_step should be a real number.',
            id='parser_invalid_real_tail',
        ),
        pytest.param(
            _unknown_keyword_input(32),
            "'unknown_32' is an invalid keyword.",
            id='parser_32_tokens_dispatches',
        ),
        pytest.param(
            _unknown_keyword_input(33),
            "'unknown_33' is an invalid keyword.",
            id='parser_33_tokens_dispatches',
        ),
        pytest.param(
            POTENTIAL + 'velocity 300' + ' 0' * 31 + '\n',
            'velocity should have 1 or 3 parameters.',
            id='parser_long_velocity_rejected',
        ),
    ],
)
def test_parser_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize(
    'run_input, expected_stderr, expected_stdout',
    [
        pytest.param(
            'potential potential.txt\n'
            'replicate 1 1 1\n'
            'unreachable_after_late_replicate\n',
            'replicate must be the first effective command.',
            None,
            id='replicate_after_potential',
        ),
        pytest.param(
            'velocity 300 seed 20260920\n'
            'replicate 1 1 1\n'
            'unreachable_after_late_replicate\n'
            'potential potential.txt\n',
            'replicate must be the first effective command.',
            None,
            id='replicate_after_velocity',
        ),
        pytest.param(
            'velocity 300 seed 20260920\n'
            'change_box 6\n'
            'potential potential.txt\n'
            'time_step 0.1\n'
            '\n'
            'ensemble nve\n'
            'run 1\n'
            '\n'
            'replicate 1 1 1\n'
            'unreachable_after_late_replicate\n',
            'replicate must be the first effective command.',
            '1 steps completed.',
            id='replicate_after_run',
        ),
        pytest.param(
            'replicate 1 1 1\n'
            'replicate 1 1 1\n'
            'unreachable_after_duplicate_replicate\n'
            'potential potential.txt\n',
            'replicate must be the first effective command.',
            'Replicate cell by 1 * 1 * 1.',
            id='replicate_duplicate',
        ),
    ],
)
def test_replicate_rejection(tmp_path, gpumd_command, run_input, expected_stderr, expected_stdout):
    assert_rejected_input(
        tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS,
        expected_stdout=expected_stdout,
    )


@pytest.mark.parametrize('direction', ['x', 'y', 'z'])
@pytest.mark.parametrize('model', ['nep', 'nep_spin'])
def test_obsolete_nep_partition_direction(tmp_path, gpumd_command, model, direction):
    if model == 'nep_spin':
        from spin_fixtures import FIXTURE, load_fixture, write_xyz

        _, reference = load_fixture()
        write_xyz(tmp_path / 'model.xyz', reference['cases']['noncollinear'])
        inputs = {'potential.txt': FIXTURE / 'c3l2s2_fege.nep'}
    else:
        inputs = {
            'model.xyz': REPO_ROOT / 'tests/regression/gpumd/fixtures/systems/t10_diamond_si.xyz',
            'potential.txt': REPO_ROOT / 'potentials/nep/Si_2022_NEP4_3body.txt',
        }
    assert_rejected_input(
        tmp_path, gpumd_command,
        f'potential potential.txt {direction}\nensemble nve\nrun 1\n',
        'Remove the partition direction.', inputs,
    )


@pytest.mark.parametrize('command', [
    'change_box 0', 'velocity_ramp vx 0 0 x 0 12', 'correct_velocity 1',
    'add_random_force 0.05', 'minimize sd 1e-6 1', 'ensemble nve', 'run 1',
])
def test_velocity_order(tmp_path, gpumd_command, command):
    assert_rejected_input(
        tmp_path, gpumd_command, POTENTIAL + command + '\nvelocity 300\n',
        'velocity must appear before', CU_INPUTS,
    )


def test_velocity_once(tmp_path, gpumd_command):
    assert_rejected_input(
        tmp_path, gpumd_command, POTENTIAL + 'velocity 300\nvelocity 400\n',
        'velocity can only appear once', CU_INPUTS,
    )


@pytest.mark.parametrize('command', ['minimize sd 1e-6 1', 'ensemble nve\ndump_thermo 1\nrun 1'])
def test_all_potentials_before_calculation(tmp_path, gpumd_command, command):
    assert_rejected_input(
        tmp_path, gpumd_command, POTENTIAL + command + '\n' + POTENTIAL,
        'all potential commands must appear before the first minimize or run', CU_INPUTS,
    )
