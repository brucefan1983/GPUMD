"""Ensemble argument and run-state validation through gpumd."""

import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


MD_PREFIX = 'replicate 6 6 6\n' + POTENTIAL + 'velocity 300 seed 20260916\n'
MD_SETUP = MD_PREFIX + 'time_step 0.2\n'


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            POTENTIAL + 'ensemble no_such_integrator\n',
            'Invalid ensemble type.',
            id='invalid_unknown_ensemble',
        ),
        pytest.param(
            POTENTIAL + 'ensemble npt_mttk temp 300 300 aniso 0 0 couple bad tperiod 100 '
            'pperiod 1000\n',
            'Wrong inputs for couple keyword.',
            id='invalid_mttk_couple',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_nhc 300 20 20 0 0\n',
            'Source and sink cannot be the same group.',
            id='invalid_heat_same_group',
        ),
        pytest.param(
            POTENTIAL + 'ensemble pimd 3 300 300 20\n',
            'number of beads should be an even number.',
            id='invalid_pimd_odd_beads',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300 20\n'
            'move 2 0.0001 0 0\n'
            'run 1\n'
            '\n',
            'It is not allowed to have moving group but no fixed group.',
            id='invalid_move_without_fix',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_ttm 300 20 20 0 2 0 0 1.0 1.0 0.005 0.02 0.0 100.0 '
            '1 1 1 300\n',
            'TTM metal group cannot overlap with the heat source or sink group.',
            id='invalid_ttm_overlap',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve extra\n',
            'ensemble nve should have 0 parameter.',
            id='invalid_nve_parameter',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300\n',
            'ensemble nvt_ber should have 3 parameters.',
            id='invalid_nvt_ber_parameter_count',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300 0.5\n',
            'Temperature coupling should >= 1.',
            id='invalid_nvt_ber_coupling',
        ),
        pytest.param(
            MD_SETUP + 'ensemble npt_ber 300 300 20 0 100\n',
            'ensemble npt_ber should have 6, 10, or 16 parameters.',
            id='invalid_npt_ber_parameter_count',
        ),
        pytest.param(
            MD_SETUP + 'ensemble npt_ber 300 300 20 0 0 1000\n',
            'elastic modulus should > 0.',
            id='invalid_npt_ber_modulus',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_nhc 300 300\n',
            'ensemble nvt_nhc should have 3 parameters.',
            id='invalid_nvt_nhc_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_bdp 300 300\n',
            'ensemble nvt_bdp should have 3 parameters.',
            id='invalid_nvt_bdp_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_lan 300 300\n',
            'ensemble nvt_lan should have 3 parameters.',
            id='invalid_nvt_lan_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_bao 300 300\n',
            'ensemble nvt_bao should have 3 parameters.',
            id='invalid_nvt_bao_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_lan 300 20 20 0.0 0.6 0.0 1.0 0.0 1.0 0.4 1.0 0.0 '
            '1.0 0.0 1.0\n',
            'Heat source and sink regions cannot overlap.',
            id='invalid_heat_lan_region_overlap',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_qtb 300 300\n',
            'ensemble nvt_qtb should have 3 required parameters plus optional key-value pairs.',
            id='invalid_nvt_qtb_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble npt_scr 300 300 20 0 100\n',
            'ensemble npt_scr should have 6, 10, or 16 parameters.',
            id='invalid_npt_scr_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_hybrid nhc lan 300 20\n',
            'ensemble heat_hybrid needs at least 7 parameters.',
            id='invalid_heat_hybrid_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble ttm 0 0 1.0 1.0 0.005 0.02 0.0 100.0 1 1 1\n',
            'ensemble ttm should have 12 required parameters plus optional key-value pairs.',
            id='invalid_ttm_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble pimd 4 300 300\n',
            'ensemble pimd should have 4, 7, 11, or 17 parameters, optionally followed by '
            'eco omega_max_cm1.',
            id='invalid_pimd_parameter_count',
        ),
        pytest.param(
            'replicate 6 6 6\n'
            'potential potential.txt\n'
            'ensemble rpmd 4\n'
            'run 1\n',
            'Cannot use RPMD or TRPMD before PIMD',
            id='invalid_rpmd_before_pimd',
        ),
        pytest.param(
            MD_PREFIX + 'time_step 0.1\n'
            'ensemble pimd 4 300 300 20\n'
            'run 1\n'
            'ensemble pimd 6 300 300 20\n'
            'run 1\n',
            'Cannot change the number of beads for PIMD runs',
            id='invalid_pimd_change_beads',
        ),
        pytest.param(
            MD_SETUP + 'run 1\n',
            'An ensemble must be specified before each run.',
            id='invalid_run_without_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n'
            'run 1\n'
            'run 1\n',
            'An ensemble must be specified before each run.',
            id='invalid_second_run_without_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n'
            'ensemble nve\n'
            'run 1\n',
            'Only one ensemble can be specified before each run.',
            id='invalid_duplicate_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n',
            'The last ensemble is not followed by a run.',
            id='invalid_ensemble_without_run',
        ),
    ],
)
def test_ensemble_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'ensemble\n' + POTENTIAL,
            "Keyword 'ensemble' requires an ensemble type.",
            id='parsing_bare_ensemble',
        ),
        pytest.param(
            'ensemble msst\n' + POTENTIAL,
            'ensemble msst requires a direction and a shock velocity.',
            id='parsing_dangling_msst_required',
        ),
        pytest.param(
            'ensemble msst x 1 qmass\n' + POTENTIAL,
            'Missing value for qmass keyword.',
            id='parsing_dangling_msst_qmass',
        ),
        pytest.param(
            'ensemble nvt_mttk temp 300 300 tperiod\n' + POTENTIAL,
            'Missing value for tperiod keyword.',
            id='parsing_dangling_mttk_tperiod',
        ),
        pytest.param(
            'ensemble nvt_mttk temp 300\n' + POTENTIAL,
            'Keyword temp requires two values.',
            id='parsing_dangling_mttk_temp_pair',
        ),
        pytest.param(
            'ensemble ti_as tswitch\n' + POTENTIAL,
            'Missing value for tswitch keyword.',
            id='parsing_dangling_ti_as_tswitch',
        ),
        pytest.param(
            'ensemble ti_rs tequil\n' + POTENTIAL,
            'Missing value for tequil keyword.',
            id='parsing_dangling_ti_rs_tequil',
        ),
        pytest.param(
            'ensemble nphug p0\n' + POTENTIAL,
            'Missing value for p0 keyword.',
            id='parsing_dangling_nphug_p0',
        ),
        pytest.param(
            'ensemble ti spring Si\n' + POTENTIAL,
            'Spring type requires a force constant.',
            id='parsing_dangling_ti_spring_pair',
        ),
        pytest.param(
            'ensemble ti_spring spring\n' + POTENTIAL,
            'Spring keyword requires at least one type and force constant pair.',
            id='parsing_empty_ti_spring_alias',
        ),
        pytest.param(
            'ensemble ti_liquid sigmasqrd\n' + POTENTIAL,
            'Missing value for sigmasqrd keyword.',
            id='parsing_dangling_ti_liquid_sigmasqrd',
        ),
        pytest.param(
            'ensemble wall_mirror vp\n' + POTENTIAL,
            'Missing value for vp keyword.',
            id='parsing_dangling_wall_mirror_vp',
        ),
        pytest.param(
            'ensemble wall_piston thickness\n' + POTENTIAL,
            'Missing value for thickness keyword.',
            id='parsing_dangling_wall_piston_thickness',
        ),
        pytest.param(
            'ensemble wall_harmonic k\n' + POTENTIAL,
            'Missing value for k keyword.',
            id='parsing_dangling_wall_harmonic_k',
        ),
    ],
)
def test_ensemble_option_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)
