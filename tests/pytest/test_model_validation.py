"""Reject incompatible model and global potential settings through gpumd."""

import pytest

from input_validation_helpers import REPO_ROOT, assert_rejected_input


REGRESSION_FIXTURES = REPO_ROOT / 'tests/regression/gpumd/fixtures'
PYTEST_FIXTURES = REPO_ROOT / 'tests/pytest/fixtures'

CARBON_INPUTS = {
    'model.xyz': REGRESSION_FIXTURES / 'systems/observer_carbon_159.xyz',
    'C_2022_NEP4.txt': REPO_ROOT / 'potentials/nep/C_2022_NEP4.txt',
    'C_2022_NEP4_MODIFIED.txt': REGRESSION_FIXTURES / 'potentials/C_2022_NEP4_MODIFIED.txt',
}
QNEP_INPUTS = {
    'model.xyz': PYTEST_FIXTURES / 'structures/BaTiO3-nat40-rattled.xyz',
    'qnep_mode1_BaTiO3.txt': PYTEST_FIXTURES / 'models/qnep_mode1_BaTiO3.txt',
}
MULTIPLE_NEP_INPUTS = {
    'model.xyz': PYTEST_FIXTURES / 'structures/observer_pbte_250.xyz',
    'PbTe.txt': PYTEST_FIXTURES / 'models/observer_PbTe.txt',
    'PbTe_modified.txt': PYTEST_FIXTURES / 'models/observer_PbTe_modified.txt',
}
DIPOLE_INPUTS = {
    'model.xyz': REGRESSION_FIXTURES / 'systems/tnep_dipole_27.xyz',
    'nep.txt': REGRESSION_FIXTURES / 'models/tnep_base_27.txt',
    'dipole.txt': REGRESSION_FIXTURES / 'models/tnep_dipole.txt',
}
POLARIZABILITY_INPUTS = {
    'model.xyz': REGRESSION_FIXTURES / 'systems/tnep_polarizability_320.xyz',
    'nep.txt': REGRESSION_FIXTURES / 'models/tnep_polar_base_nep4.txt',
    'polar.txt': REGRESSION_FIXTURES / 'models/tnep_polarizability_nep4.txt',
}
RESPONSE_SETUP = 'potential nep.txt\ntime_step 1\nvelocity 300 seed 20260919\nensemble nve\n'
RESPONSE_ERROR = 'NEP_Response requires model nep_dipole or nep_polarizability.'


@pytest.mark.parametrize(
    'inputs, run_input, expected_stderr',
    [
        pytest.param(
            {
                'model.xyz': REGRESSION_FIXTURES / 'systems/t10_eam_alloy_cuni.xyz',
                'potential.txt': REPO_ROOT / 'potentials/eam/CuNi.eam.alloy',
            },
            'potential potential.txt 150\nunreachable_after_eam_alloy_limit\n',
            'EAM/alloy expects only the potential filename.',
            id='eam_alloy_neighbor_limit',
        ),
        pytest.param(
            CARBON_INPUTS,
            'potential C_2022_NEP4.txt\n'
            'dftd3 pbe 4 3\n'
            'dftd3 pbe 4 3\n'
            'unreachable_after_duplicate_dftd3\n',
            'dftd3 can only appear once.',
            id='dftd3_duplicate',
        ),
        pytest.param(
            QNEP_INPUTS,
            'potential qnep_mode1_BaTiO3.txt\n'
            'kspace ewald\n'
            'kspace pppm\n'
            'unreachable_after_duplicate_kspace\n',
            'kspace can only appear once.',
            id='kspace_duplicate',
        ),
        pytest.param(
            MULTIPLE_NEP_INPUTS,
            'potential PbTe.txt\n'
            'potential PbTe_modified.txt\n'
            'potential_mode average\n'
            'velocity 1\n'
            'time_step 1\n'
            'ensemble nve\n'
            'run 2\n',
            'The atomic species and/or the order of the species are not consistent '
            'between the multiple potential',
            id='multiple_nep_species_mismatch',
        ),
    ],
)
def test_potential_rejection(tmp_path, gpumd_command, inputs, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, inputs)


@pytest.mark.parametrize(
    'inputs, run_input, expected_stderr, expected_outputs',
    [
        pytest.param(
            DIPOLE_INPUTS,
            RESPONSE_SETUP + 'dump_dipole 1 nep.txt\nrun 10\n',
            RESPONSE_ERROR,
            ('dipole.out',),
            id='dump_dipole_invalid_model',
        ),
        pytest.param(
            DIPOLE_INPUTS,
            RESPONSE_SETUP + 'dump_dipole 1\nrun 10\n',
            'dump_dipole should have 2 parameters.',
            (),
            id='dump_dipole_missing_model',
        ),
        pytest.param(
            POLARIZABILITY_INPUTS,
            RESPONSE_SETUP + 'dump_polarizability 1 nep.txt\nrun 10\n',
            RESPONSE_ERROR,
            ('polarizability.out',),
            id='dump_polarizability_invalid_model',
        ),
        pytest.param(
            POLARIZABILITY_INPUTS,
            RESPONSE_SETUP + 'dump_polarizability 1\nrun 10\n',
            'dump_polarizability should have 2 parameters.',
            (),
            id='dump_polarizability_missing_model',
        ),
    ],
)
def test_response_model_rejection(
    tmp_path, gpumd_command, inputs, run_input, expected_stderr, expected_outputs
):
    assert_rejected_input(
        tmp_path, gpumd_command, run_input, expected_stderr, inputs,
        expected_outputs=expected_outputs,
    )


@pytest.mark.parametrize('potential, expected', [
    ('tersoff_1988 1 Si\n1 1 1 1 1 0 1 1 0 3 4 3 0 1', 'n > 0 for I J J'),
    ('tersoff_1988 1 Si\n1 1 1 1 1 1 1 0 0 3 4 3 0 1', 'd > 0'),
    ('tersoff_1989 1 Si\n1 1 1 1 1 0 1 1 0 3 4', 'n > 0'),
    ('tersoff_1989 3 Si Ge C\n1 1 1 1 1 1 1 1 0 3 4', 'only one or two elements'),
    ('tersoff_1988 1 Si\n1 1 1 1 1 1 0 1 0 3 4 3 15 1', 'Tersoff numerical overflow'),
    ('tersoff_1989 1 Si\n1 1 1 1 100 30 0 1 0 3 4', 'Tersoff numerical overflow'),
])
def test_tersoff_parameter_limits(tmp_path, gpumd_command, potential, expected):
    (tmp_path / 'model.xyz').write_text(
        '3\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        'Si 8 8 8\nSi 11 8 8\nSi 7 8 8\n')
    (tmp_path / 'potential.txt').write_text(potential + '\n')
    assert_rejected_input(
        tmp_path, gpumd_command,
        'potential potential.txt\ntime_step 0\nensemble nve\nrun 1\n', expected, {})
