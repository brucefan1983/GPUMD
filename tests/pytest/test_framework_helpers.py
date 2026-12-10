"""Host-side checks of native test infrastructure (no GPU or calorine needed)."""
from spin_training_helpers import maximum_error, parity_tolerance
import os
from pathlib import Path

import pytest

from tests.common.output_checks import (
    ComparisonError, snapshot_flat_inputs, validate_flat_run_directory,
)
from tests.common.runtime import find_executable, require_executable


def test_native_directory_contract(tmp_path):
    source = tmp_path / 'run.in'
    source.write_text('run 1\n')
    initial = snapshot_flat_inputs(tmp_path)
    output = tmp_path / 'data.out'
    output.write_text('1 2\n')
    def validate(**kwargs):
        validate_flat_run_directory(tmp_path, initial, ('data.out',), 'test', **kwargs)
    validate()
    extra = tmp_path / 'unexpected.out'
    extra.write_text('unexpected')
    with pytest.raises(ComparisonError, match='inventory'):
        validate()
    extra.unlink()
    source.write_text('changed')
    with pytest.raises(ComparisonError, match='input changed'):
        validate()
    source.write_text('run 1\n')
    for text in ('nan', '1e999', ''):
        output.write_text(text)
        with pytest.raises(ComparisonError):
            validate()
    validate(allow_empty_outputs=('data.out',))
    output.write_bytes(b'\xff')
    with pytest.raises(ComparisonError, match='UTF-8'):
        validate(require_utf8=True)
    output.unlink()
    output.symlink_to(source)
    with pytest.raises(ComparisonError, match='non-regular'):
        validate()


def test_executable_selection(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    binary = src / 'gpumd'
    binary.touch()
    binary.chmod(0o755)
    assert find_executable(tmp_path, 'gpumd', {}) == binary
    assert require_executable(binary) == str(binary)
    missing = tmp_path / 'missing'
    assert find_executable(tmp_path, 'gpumd', {'GPUMD': str(missing)}) == missing
    with pytest.raises(ValueError, match='Required executable'):
        require_executable(missing)
    assert find_executable(tmp_path, 'nep', {'NEP_COMMAND': str(binary)}) == binary
    with pytest.raises(ValueError, match='Conflicting'):
        find_executable(tmp_path, 'gpumd', {'GPUMD': str(binary), 'GPUMD_COMMAND': str(missing)})


@pytest.mark.parametrize("comparison", [maximum_error, parity_tolerance])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", [0, 1])
def test_comparison_rejects_nonfinite(comparison, invalid, side):
    values = [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]
    values[side][0][1] = invalid
    with pytest.raises(AssertionError, match="nonfinite"):
        comparison(*values)

def test_comparison_finite_values_and_shape():
    assert maximum_error([[0.0, -2.0]], [[0.0, -1.5]]) == 0.5
    assert parity_tolerance([2.0], [-1.0]) == 5e-5 + 5e-6 * 2
    with pytest.raises(AssertionError, match="shape mismatch"):
        maximum_error([0.0], [0.0, 0.0])
    with pytest.raises(AssertionError, match="empty"):
        maximum_error([], [])
