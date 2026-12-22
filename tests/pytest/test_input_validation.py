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
            'The number of parameters should be less than 32.',
            id='parser_33_tokens_rejected',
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
            'change_box 6\n'
            'potential potential.txt\n'
            'velocity 300 seed 20260920\n'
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


@pytest.mark.parametrize('direction', ['xx', 'Y', 'xy'])
@pytest.mark.parametrize('model', ['nep', 'nep_spin'])
def test_invalid_nep_partition_direction(tmp_path, gpumd_command, model, direction):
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
        'partition direction for multi-GPU runs can only be x or y or z.', inputs,
    )
