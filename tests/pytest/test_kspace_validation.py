"""Reject invalid reciprocal-space settings through gpumd."""

import hashlib

import pytest

from input_validation_helpers import REPO_ROOT, assert_rejected_input


REGRESSION_SYSTEMS = REPO_ROOT / 'tests/regression/gpumd/fixtures/systems'
QNEP_MODEL = REPO_ROOT / 'tests/pytest/fixtures/models/qnep_mode1_BaTiO3.txt'
PPPM_INPUTS = {
    'model.xyz': REGRESSION_SYSTEMS / 'pppm_batio3_8.xyz',
    'nep.txt': QNEP_MODEL,
}
MESH_LIMIT_INPUTS = {
    'model.xyz': REPO_ROOT / 'tests/pytest/fixtures/structures/pppm_batio3_mesh_limit.xyz',
    'nep.txt': QNEP_MODEL,
}
POTENTIAL = 'potential nep.txt\n'
SPACING_ERROR = 'PPPM spacing must be a finite number between 0.2 and 2.0 A.'
KSPACE_ERROR = 'kspace requires ewald or pppm [spacing].'


@pytest.mark.parametrize(
    'command, expected_stderr',
    [
        pytest.param('kspace pppm 0', SPACING_ERROR, id='pppm_invalid_zero'),
        pytest.param('kspace pppm -1', SPACING_ERROR, id='pppm_invalid_negative'),
        pytest.param('kspace pppm nan', SPACING_ERROR, id='pppm_invalid_nan'),
        pytest.param('kspace pppm inf', SPACING_ERROR, id='pppm_invalid_inf'),
        pytest.param('kspace pppm 1.0oops', SPACING_ERROR, id='pppm_invalid_tail'),
        pytest.param('kspace pppm 1e309', SPACING_ERROR, id='pppm_invalid_overflow'),
        pytest.param('kspace pppm 1.0 2.0', KSPACE_ERROR, id='pppm_invalid_extra'),
        pytest.param('kspace', KSPACE_ERROR, id='pppm_invalid_bare'),
        pytest.param(
            'kspace ewald 1.0', 'kspace ewald does not accept spacing.',
            id='pppm_invalid_ewald_spacing',
        ),
    ],
)
def test_kspace_rejection(tmp_path, gpumd_command, command, expected_stderr):
    assert_rejected_input(
        tmp_path, gpumd_command, POTENTIAL + command + '\n', expected_stderr, PPPM_INPUTS
    )


def test_pppm_mesh_overflow(tmp_path, gpumd_command):
    # The 540 x 512 x 512 mesh must be rejected before allocation, after the
    # neighbor list has been constructed and its diagnostic written.
    assert hashlib.sha256(MESH_LIMIT_INPUTS['model.xyz'].read_bytes()).hexdigest() == (
        'b0218360043739fe7663b93954daa366f01c5eeea26aac8b241ebf11f69361b3'
    )
    assert_rejected_input(
        tmp_path, gpumd_command,
        POTENTIAL + 'kspace pppm 0.2\nensemble nve\nrun 1\n',
        'PPPM mesh is too large', MESH_LIMIT_INPUTS,
        expected_outputs=('neighbor.out',),
    )
