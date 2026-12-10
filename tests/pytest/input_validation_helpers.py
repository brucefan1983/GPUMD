"""Helpers for testing rejection by the GPUMD executable, not by a Python parser."""

import os
import shutil
import subprocess
from pathlib import Path

from tests.common.output_checks import snapshot_flat_inputs, validate_flat_run_directory
from tests.common.runtime import resolve_device_environment


REPO_ROOT = Path(__file__).resolve().parents[2]
# Share the existing physical fixture with the differential suite. Do not depend
# on its manifest, run.in files, or test runner.
CU_INPUTS = {
    'model.xyz': REPO_ROOT / 'tests/regression/gpumd/fixtures/systems/cu_grouped.xyz',
    'potential.txt': REPO_ROOT / 'potentials/eam/Cu_Zhou_2004.txt',
}
POTENTIAL = 'potential potential.txt\n'

def assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, inputs,
                          *, expected_stdout=None, expected_outputs=()):
    """Run one executable and check its rejection contract in an isolated directory.

    An unrelated failure, timeout, signal, modified input or unexpected generated
    file must not count as a successful rejection.
    """
    for name, source in inputs.items():
        shutil.copyfile(source, tmp_path / name)
    (tmp_path / 'run.in').write_bytes(run_input.encode('utf-8'))
    initial = snapshot_flat_inputs(tmp_path)

    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, timeout=120, check=False,
        env={**os.environ, **resolve_device_environment(None)},
    )
    diagnostic = (
        f'gpumd exited {result.returncode}\n'
        f'stdout:\n{result.stdout.decode("utf-8", errors="replace")}\n'
        f'stderr:\n{result.stderr.decode("utf-8", errors="replace")}'
    )
    assert result.returncode == 1, diagnostic
    assert expected_stderr.encode('utf-8') in result.stderr, diagnostic
    if expected_stdout is not None:
        assert expected_stdout.encode('utf-8') in result.stdout, diagnostic
    validate_flat_run_directory(tmp_path, initial, expected_outputs, diagnostic,
                                require_utf8=True)
