"""Helpers for testing rejection by the GPUMD executable, not by a Python parser."""

import hashlib
import math
import re
import shutil
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
# Share the existing physical fixture with the differential suite. Do not depend
# on its manifest, run.in files, or test runner.
CU_INPUTS = {
    'model.xyz': REPO_ROOT / 'tests_regression/gpumd/fixtures/systems/cu_grouped.xyz',
    'potential.txt': REPO_ROOT / 'potentials/eam/Cu_Zhou_2004.txt',
}
POTENTIAL = 'potential potential.txt\n'

# Preserve the nonfinite-token checks from the differential runner for .out files.
NUMBER_RE = re.compile(
    r'(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?(?![A-Za-z0-9_])'
)
NONFINITE_RE = re.compile(r'(?<![A-Za-z_])[-+]?(?:nan|inf(?:inity)?)(?![A-Za-z_])', re.I)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, inputs,
                          *, expected_stdout=None, expected_outputs=()):
    """Run one executable and check its rejection contract in an isolated directory.

    An unrelated failure, timeout, signal, modified input or unexpected generated
    file must not count as a successful rejection.
    """
    for name, source in inputs.items():
        shutil.copyfile(source, tmp_path / name)
    (tmp_path / 'run.in').write_bytes(run_input.encode('utf-8'))
    initial = {path.name: _digest(path) for path in tmp_path.iterdir()}

    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, timeout=120, check=False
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

    entries = list(tmp_path.iterdir())
    unsafe = [path.name for path in entries if path.is_symlink() or not path.is_file()]
    assert not unsafe, f'Unexpected non-regular paths: {unsafe}\n{diagnostic}'
    actual = {path.name for path in entries}
    expected = set(initial) | set(expected_outputs)
    assert actual == expected, (
        f'Unexpected file inventory: missing={sorted(expected - actual)}, '
        f'unexpected={sorted(actual - expected)}\n{diagnostic}'
    )
    for name, digest in initial.items():
        assert _digest(tmp_path / name) == digest, f'Input changed: {name}\n{diagnostic}'
    for name in expected_outputs:
        data = (tmp_path / name).read_bytes()
        assert data, f'Generated output is empty: {name}\n{diagnostic}'
        text = data.decode('utf-8')
        assert not NONFINITE_RE.search(text), f'Nonfinite output: {name}\n{diagnostic}'
        assert all(math.isfinite(float(match.group(0))) for match in NUMBER_RE.finditer(text)), (
            f'Numeric overflow in output: {name}\n{diagnostic}'
        )
