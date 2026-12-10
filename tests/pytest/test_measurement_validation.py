"""Reject invalid measurement options through the GPUMD executable."""

import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


# MSD option checks that must reach an actual run use the original seeded setup.
MSD_RUN_PREFIX = POTENTIAL + 'velocity 300 seed 20260918\n\nensemble nve\n'


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'replicate 3 3 3\n'
            'potential potential.txt\n'
            'velocity 300 seed 20260920\n'
            'time_step 0.1\n'
            '\n'
            'ensemble nvt_ber 300 300 10\n'
            'compute_hnemdec 2147483647 1 0.00001 0 0\n'
            'run 1\n',
            'compute for HNEMDEC should be an integer between 0 and number_of_types.',
            id='hnemdec_invalid_type',
        ),
        pytest.param(
            'compute_extrapolation nep_file\n' + POTENTIAL,
            'Missing value for nep_file keyword.',
            id='parsing_dangling_extrapolation_nep_file',
        ),
        pytest.param(
            'dump_dipole 0 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_dipole_zero',
        ),
        pytest.param(
            'dump_dipole -1 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_dipole_negative',
        ),
        pytest.param(
            'dump_polarizability 0 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_polarizability_zero',
        ),
        pytest.param(
            'dump_polarizability -1 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_polarizability_negative',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt check_interval 0\n' + POTENTIAL,
            'check_interval should be positive.',
            id='parsing_extrapolation_check_zero',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt check_interval -1\n' + POTENTIAL,
            'check_interval should be positive.',
            id='parsing_extrapolation_check_negative',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt dump_interval 0\n' + POTENTIAL,
            'dump_interval should be positive.',
            id='parsing_extrapolation_dump_zero',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt dump_interval -1\n' + POTENTIAL,
            'dump_interval should be positive.',
            id='parsing_extrapolation_dump_negative',
        ),
    ],
)
def test_measurement_option_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'compute_msd 1 2 group 1\n' + POTENTIAL,
            "Not enough arguments for option 'group'.",
            id='msd_missing_group_value',
        ),
        pytest.param(
            'compute_msd 1 2 all_groups\n' + POTENTIAL,
            "Not enough arguments for option 'all_groups'.",
            id='msd_missing_all_groups_value',
        ),
        pytest.param(
            'compute_msd 1 2 save_every\n' + POTENTIAL,
            "Not enough arguments for option 'save_every'.",
            id='msd_missing_save_every_value',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 all_groups 1 all_groups 1\nrun 2\n',
            "Option 'all_groups' cannot be specified more than once.",
            id='msd_duplicate_all_groups',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every 100 save_every 200\nrun 2\n',
            "Option 'save_every' cannot be specified more than once.",
            id='msd_duplicate_save_every',
        ),
        pytest.param(
            'compute_msd 1 2 group 1 0 all_groups 1\n' + POTENTIAL,
            "Options 'group' and 'all_groups' cannot be used together.",
            id='msd_group_all_groups_conflict',
        ),
        pytest.param(
            'compute_msd 1 2 all_groups 1 group 1 0\n' + POTENTIAL,
            "Options 'group' and 'all_groups' cannot be used together.",
            id='msd_all_groups_group_conflict',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every 0\nrun 2\n',
            'save_every should be positive.',
            id='msd_save_every_zero',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every -1\nrun 2\n',
            'save_every should be positive.',
            id='msd_save_every_negative',
        ),
    ],
)
def test_msd_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)
