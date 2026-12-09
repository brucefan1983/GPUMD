"""Independent behavior and numerical contracts for the current executables.

The case table is independent of the differential manifests. Only the low-level
output validators, text comparators and numerical formulas are shared with the
old runner, pending the framework cleanup. No baseline is executed here.
"""

import difflib
from functools import lru_cache
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pytest

from contract_cases import CASES, FIXTURES, POST_CHECKS, PPPM_CHECKS, RELATIONS


REPO_ROOT = Path(__file__).resolve().parents[1]
# Import the unchanged low-level oracles without duplicating them. The regression
# runner's CLI, manifests, workdir management and dual-version execution are
# deliberately not used. Keep its temporary import path local to these imports.
sys.path.insert(0, str(REPO_ROOT / 'tests_regression'))
try:
    import post_checks
    import run_regression as checks
    from gpumd import pppm_checks
finally:
    sys.path.pop(0)


def _references(relation):
    if relation['operation'] == 'concat':
        return [*relation['parts'], relation['result']]
    return relation['members']


def test_contract_inventory():
    """Protect the migrated coverage and ensure all read-only data resolve."""
    assert len(RELATIONS) == 25
    assert len(POST_CHECKS) == 9
    assert len(PPPM_CHECKS) == 24
    referenced = {ref['case'] for rel in RELATIONS.values() for ref in _references(rel)}
    assert set(CASES) == referenced | POST_CHECKS.keys() | PPPM_CHECKS.keys()
    assert len(CASES) == 55
    assert set(FIXTURES) == {case.fixture for case in CASES.values()}

    for relation_id, relation in RELATIONS.items():
        assert relation['operation'] in {'equal', 'concat', 'numeric_equal'}
        if relation['operation'] == 'concat':
            assert relation['parts']
        else:
            assert len(relation['members']) >= 2
        for ref in _references(relation):
            assert ref['output'] in CASES[ref['case']].outputs, (relation_id, ref)
            assert CASES[ref['case']].program == 'gpumd'
    numeric = {key: value for key, value in RELATIONS.items()
               if value['operation'] == 'numeric_equal'}
    assert set(numeric) == {'pppm_default_equivalence_thermo', 'pppm_default_equivalence_state'}
    assert numeric['pppm_default_equivalence_thermo']['comparison']['atol'] == 1e-7
    assert numeric['pppm_default_equivalence_state']['comparison']['atol'] == 2e-5
    assert all(rel['comparison']['rtol'] == 0 for rel in numeric.values())
    assert checks.sha256_file(REPO_ROOT / FIXTURES['neighbor_alias_control']['model.xyz']) == (
        'a3ab3c1eff0e29c96fdb5e706d3ae9412e9c79a7b2ac6adbf86faef27a96cfdb'
    )
    assert RELATIONS['neighbor_alias_translation_invariance']['members'] == [
        {'case': 'neighbor_alias_aliased', 'output': 'thermo.out'},
        {'case': 'neighbor_alias_control', 'output': 'thermo.out'},
    ]
    assert RELATIONS['msd_option_order_equality']['members'] == [
        {'case': 'msd_options_canonical', 'output': 'msd.out'},
        {'case': 'msd_options_reversed', 'output': 'msd.out'},
    ]

    for case_id, case in CASES.items():
        assert case.program in {'gpumd', 'nep'}
        assert case.timeout_s > 0
        assert (REPO_ROOT / case.input_path).is_file(), case_id
        inputs = FIXTURES[case.fixture]
        assert all((REPO_ROOT / source).is_file() for source in inputs.values()), case_id
        input_name = 'nep.in' if case.program == 'nep' else 'run.in'
        assert input_name not in inputs
        assert not set(inputs).intersection(case.outputs), case_id
        assert input_name not in case.outputs
        assert len(case.outputs) == len(set(case.outputs)), case_id
        assert set(case.allow_empty_outputs) <= set(case.outputs), case_id
    for case_id, specs in POST_CHECKS.items():
        for spec in specs:
            post_checks.validate_spec(spec, case_id)
    for spec in PPPM_CHECKS.values():
        pppm_checks.validate_spec(spec)


def _execute_case(root, command, case_id):
    case = CASES[case_id]
    workdir = root / 'run'
    workdir.mkdir()
    for target, source in FIXTURES[case.fixture].items():
        shutil.copyfile(REPO_ROOT / source, workdir / target)
    input_name = 'nep.in' if case.program == 'nep' else 'run.in'
    shutil.copyfile(REPO_ROOT / case.input_path, workdir / input_name)
    initial = {path.name: checks.sha256_file(path) for path in workdir.iterdir()}

    executable = Path(command).resolve()
    stdout_path, stderr_path = root / 'stdout.txt', root / 'stderr.txt'
    # Keep streams outside the executable's workdir: an output named stdout.txt
    # or stderr.txt must still be detected as an unexpected generated file.
    with stdout_path.open('wb') as stdout, stderr_path.open('wb') as stderr:
        result = subprocess.run(
            [str(executable)], cwd=workdir, stdout=stdout, stderr=stderr,
            timeout=case.timeout_s, check=False,
            env={**os.environ, **checks.resolve_device_environment(None)},
        )
    diagnostic = f'{case_id}: exit={result.returncode}; logs: {root}'
    assert result.returncode == 0, diagnostic
    if case.stdout_contains is not None:
        assert case.stdout_contains.encode('utf-8') in checks.normalize_stdout(
            stdout_path.read_bytes()), diagnostic
    if case.stderr_contains is not None:
        assert case.stderr_contains.encode('utf-8') in checks.normalize_stderr(
            stderr_path.read_bytes()), diagnostic

    entries = list(workdir.iterdir())
    unsafe = [path.name for path in entries if path.is_symlink() or not path.is_file()]
    assert not unsafe, f'{diagnostic}; non-regular paths: {unsafe}'
    expected = set(initial) | set(case.outputs)
    actual = {path.name for path in entries}
    assert actual == expected, (
        f'{diagnostic}; missing={sorted(expected - actual)}, '
        f'unexpected={sorted(actual - expected)}'
    )
    for name, digest in initial.items():
        assert checks.sha256_file(workdir / name) == digest, f'{diagnostic}; input changed: {name}'
    for name in case.outputs:
        checks.validate_generated_output(
            workdir / name, name, f'{case_id}:{name}',
            allow_empty=name in case.allow_empty_outputs,
        )
    return {'workdir': workdir, 'stdout_path': stdout_path, 'stderr_path': stderr_path}


@pytest.fixture(scope='module')
def contract_run(tmp_path_factory):
    """Reuse successful executions for all relations and independent checks."""

    @lru_cache(maxsize=None)
    def run(case_id, command):
        # A fresh workdir per invocation, including a retry after a failed run.
        directory = tmp_path_factory.mktemp(case_id)
        return _execute_case(directory, command, case_id)

    # No global cache or shared regression .work directory.
    return run


class _DiffRecorder:
    """Store comparison diagnostics in this test's own pytest directory."""

    def __init__(self, path):
        self.path = path
        self.count = 0

    def text_diff(self, label, left, right, left_name='reference', right_name='candidate'):
        self.count += 1
        path = self.path / f'{self.count:02d}.diff'
        path.write_text(''.join(difflib.unified_diff(
            left.splitlines(keepends=True), right.splitlines(keepends=True),
            fromfile=f'{left_name}/{label}', tofile=f'{right_name}/{label}',
        )), encoding='utf-8')
        return str(path)


@pytest.mark.parametrize('relation_id', list(RELATIONS))
def test_relation(relation_id, gpumd_command, contract_run, tmp_path):
    relation = RELATIONS[relation_id]
    recorder = _DiffRecorder(tmp_path)

    def output(ref):
        workdir = contract_run(ref['case'], gpumd_command)['workdir']
        return workdir / ref['output']

    if relation['operation'] == 'concat':
        parts = [output(ref) for ref in relation['parts']]
        combined = b''.join(path.read_bytes() for path in parts)
        result = output(relation['result'])
        checks.compare_exact_bytes(combined, result.read_bytes(), relation_id, recorder,
                                   ' + '.join(str(path) for path in parts), str(result))
        return

    reference, *members = [output(ref) for ref in relation['members']]
    for member in members:
        if relation['operation'] == 'numeric_equal':
            comparison = relation['comparison']
            checks.compare_numeric_text(
                reference.read_bytes().decode('utf-8'), member.read_bytes().decode('utf-8'),
                f'{relation_id}: {reference} vs {member}', comparison['rtol'], comparison['atol'],
                recorder,
            )
        else:
            assert relation['operation'] == 'equal'
            checks.compare_exact_bytes(reference.read_bytes(), member.read_bytes(), relation_id,
                                       recorder, str(reference), str(member))


@pytest.mark.parametrize('case_id', list(POST_CHECKS))
def test_numeric_contract(case_id, request, contract_run):
    command = request.getfixturevalue(f'{CASES[case_id].program}_command')
    result = contract_run(case_id, command)
    post_checks.run(POST_CHECKS[case_id], result['workdir'])


@pytest.mark.parametrize('case_id', list(PPPM_CHECKS))
def test_pppm_mesh_contract(case_id, gpumd_command, contract_run):
    result = contract_run(case_id, gpumd_command)
    pppm_checks.check(PPPM_CHECKS[case_id], result)
