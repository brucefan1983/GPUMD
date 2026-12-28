from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import checks
from checks import CheckError, exact, require_metrics

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'tests'))
from common.output_checks import RUN_PERFORMANCE_RE, sha256_file
from common.runtime import require_executable


NEGATIVE = ('invalid_count', 'reject')


def devices(backend, selection):
    key = 'HIP_VISIBLE_DEVICES' if backend == 'hip' else 'CUDA_VISIBLE_DEVICES'
    inherited = os.environ.get(key, os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    values = (inherited if selection is None else selection).split(',')
    values = [value.strip() for value in values]
    exact(len(set(values)) == len(values) and 1 <= len(values) <= 8,
          'Select 1 to 8 distinct devices')
    for value in values:
        exact(re.fullmatch(r'(?:\d+|(?:GPU|MIG|MIG-GPU)-[\w./-]+)', value),
              f'Invalid device {value!r}')
    return values


def environment(backend, visible, kind, p, override=None):
    env = os.environ.copy()
    for name in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'GPUMD_ZHEYONG_PARTITIONS', 'GPUMD_PARTITION_AXIS'):
        env.pop(name, None)
    count = p if kind == 'physical' else 1
    exact(1 <= count <= len(visible), 'Insufficient selected GPUs')
    key = 'HIP_VISIBLE_DEVICES' if backend == 'hip' else 'CUDA_VISIBLE_DEVICES'
    env[key] = ','.join(visible[:count])
    if kind == 'logical':
        env['GPUMD_ZHEYONG_PARTITIONS'] = str(p if override is None else override)
    env['OMP_NUM_THREADS'] = '1'
    return env


def validate_log(case, kind, p, status, log, backend):
    finished = 'Finished running GPUMD.' in log
    failed = 'CUDA Error' in log or 'HIP Error' in log
    if failed:
        diagnostic = re.search(r'Error text:\s*([^\n]+)', log)
        raise CheckError(diagnostic[1] if diagnostic else f'{backend} runtime error')
    exact('DEBUG is on:' in log, 'Use -DDEBUG for reproducible GPUMD comparisons')
    visible = p if kind == 'physical' else 1
    exact(re.findall(r'number of GPUs = (\d+)', log) == [str(visible)], 'Incorrect visible GPU count')
    raw = log.encode()
    reports = list(RUN_PERFORMANCE_RE.finditer(raw))
    limit = case.spec.get('neighbor_limit')
    if case.kind in NEGATIVE:
        exact(status != 0 and not finished, 'Expected failure, GPUMD succeeded')
        exact(status > 0 and 'Input Error' in log and case.reason in log,
              f'Expected input error containing {case.reason!r}')
        if case.name == 'geometry_shrink':
            exact(f'GPU partitions along x = {p}.' in log and len(reports) == 1
                  and raw.find(b'Change box:') >= reports[0].end(),
                  'Expected first run to complete before shrinking the box')
        if limit is None:
            return {}
    else:
        exact(status == 0 and finished, f'GPUMD did not finish normally (status {status})')
    distributed = (case.kind == 'distributed' and p > 1) or limit is not None
    partitions = re.findall(r'GPU partitions along ([xyz]) = (\d+)\.', log)
    expected = [(case.axis, str(p))] if distributed else []
    exact(partitions == expected, f'Expected partition log {expected}, found {partitions}')
    reasons = re.findall(r'Using GPU 0 only: (.+)', log)
    expected = [case.reason] if case.kind == 'fallback' and p > 1 else []
    exact(reasons == expected, f'Expected fallback {expected}, found {reasons}')
    peers = re.findall(r'GPU-(\d+) (can|cannot) access GPU-(\d+)\.', log)
    count = visible if distributed else 1
    pairs = [(str(i), str(j)) for i in range(count) for j in range(count) if i != j]
    exact(sorted((a, b) for a, mode, b in peers) == sorted(pairs), 'Incomplete or duplicate peer matrix')
    if limit is not None:
        owners = re.findall(r'Partition (\d+), local index\.', log)
        exact(p > 1 and len(owners) == 1 and int(owners[0]) < p, 'Expected one valid overflow partition')
        match = re.search(r'Error text:\s*' + re.escape(case.reason) +
                          r' \d+ is (\d+), exceeding the model limit of (\d+)\.', log)
        exact(match and int(match[1]) > int(match[2]) == limit, f'Expected neighbor count above limit {limit}')
        return {}
    info = dict(visible=visible, partitions=partitions, fallback=reasons, peers=peers,
                gpu_names=re.findall(r'Device name:\s+([^\n]+)', log))
    if case.kind == 'replica':
        exact(f'visible/used GPUs: {visible}/{min(2, visible)};' in log, 'Unexpected REMD allocation')
        return info
    steps = [int(x) for x in re.findall(r'^run\s+(\d+)', case.files['run.in'], re.M)]
    if case.name in ('dispatch_deposit', 'dispatch_gcmc'):
        steps = [1, 1]
    actual = [int(x) for x in re.findall(r'^Run (\d+) steps\.', log, re.M)]
    exact(actual == steps and steps, f'Expected run steps {steps}, got {actual}')
    layout = '1 GPU'
    if distributed:
        layout = f'{p} GPUs' if kind == 'physical' else f'1 GPU, {p} logical partitions'
        layout += f' along {case.axis}'
    exact([int(m['steps']) for m in reports] == steps and
          all(m['devices'].decode() == layout for m in reports), 'Unexpected run performance header')
    rates = [float(m['rate']) for m in reports]
    elapsed = [float(m['elapsed']) for m in reports]
    exact(all(math.isfinite(x) and x > 0 for x in rates + elapsed), 'Invalid timing records')
    info.update(rates=rates, elapsed=elapsed)
    return info


def stage(files, directory):
    directory.mkdir(parents=True)
    for name, value in files.items():
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, Path):
            shutil.copyfile(value, dest)
        elif isinstance(value, bytes):
            dest.write_bytes(value)
        else:
            dest.write_text(value, encoding='utf-8')


def run_process(binary, directory, env, timeout, log):
    with log.open('w') as stream:
        process = subprocess.Popen([str(binary)], cwd=directory, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def cuda_startup_error(status, text):
    return (status > 0 and 'GPU information:' in text and 'number of GPUs =' not in text
            and text.count('CUDA Error:') == 1 and 'Started running GPUMD.' not in text
            and re.search(r'CUDA Error:\s*File:\s*(?:\S*/)?utilities/main_common\.cu\s+'
                          r'Line:\s*50\s+Error code:\s*1\s+Error text:\s*invalid argument\s*(?:\n|$)', text)
            is not None)


class Runner:
    def __init__(self, root, args, targets, report):
        self.repo = REPO
        self.root = root
        self.args = args
        self.report = report
        self.binaries = {'single': args.single.resolve()}
        if 'logical' in targets:
            self.binaries['logical'] = args.zheyong.resolve()
        self.references = {}
        self.hashes = {}
        self.controls = {}
        for name, path in self.binaries.items():
            require_executable(path)
            info = dict(path=str(path), sha256=self.digest(path))
            report['executables'][name] = info
            print(f"{name}: {path}  SHA256 {info['sha256']}")
        exact(len({self.digest(path) for path in self.binaries.values()}) == len(self.binaries),
              'Use distinct builds for normal and -DZHEYONG modes')

    def digest(self, path):
        st = path.stat()
        key = (path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if key not in self.hashes:
            self.hashes[key] = sha256_file(path)
        return self.hashes[key]

    def fingerprint(self, case):
        parts = []
        for name, value in sorted(case.files.items()):
            if isinstance(value, Path):
                digest = self.digest(value)
            else:
                data = value if isinstance(value, bytes) else value.encode()
                digest = hashlib.sha256(data).hexdigest()
            parts.append((name, digest))
        return hashlib.sha256(repr(parts).encode()).hexdigest()

    def execute(self, case, kind, p, directory):
        build = 'logical' if kind == 'logical' else 'single'
        binary = self.binaries[build]
        expected = self.report['executables'][build]['sha256']
        exact(self.digest(binary) == expected, 'Executable changed during tests')
        env = environment(self.args.backend, self.args.devices, kind, p, case.spec.get('value'))
        if case.name not in ('auto', 'si_auto', 'vacuum') and not case.name.startswith('geometry_auto_'):
            env['GPUMD_PARTITION_AXIS'] = case.axis
        stage(case.files, directory)
        for i in range(case.spec.get('executions', 1)):
            path = directory / ('run.log' if not i else f'run-{i+1}.log')
            for attempt, delay in enumerate((2, 5, 0), 1):
                status = run_process(binary, directory, env, self.args.timeout, path)
                log = path.read_text(errors='replace')
                if not delay or self.args.backend != 'cuda' or not cuda_startup_error(status, log):
                    break
                saved = path.rename(path.with_name(f'{path.stem}-startup-{attempt}.log'))
                self.report.setdefault('startup_failures', []).append(str(saved))
                print(f'CUDA startup failed. Saved {saved}. Retrying in {delay}s.')
                time.sleep(delay)
            try:
                info = validate_log(case, kind, p, status, log, self.args.backend)
            except CheckError as error:
                raise CheckError(f"{path}: {error}\n" + '\n'.join(log.splitlines()[-25:])) from error
        exact(self.digest(binary) == expected, 'Executable changed during tests')
        return info

    def restart(self, case, kind, p, directory):
        text = case.spec['split']
        files = dict(case.files)
        files['run.in'] = text
        initial, = checks.frames(directory / 'model.xyz')
        for stage_name in ('prefix', 'continuation'):
            path = directory / stage_name
            self.execute(replace(case, files=files), kind, p, path)
            files['model.xyz'] = path / 'restart.xyz'
            restart, = checks.frames(files['model.xyz'])
            schema = case.spec.get('restart_schema', checks.RESTART_SCHEMA)
            checks.check_identity(restart, initial, range(initial['n']), schema)
        for name in ('restart.xyz', 'state.xyz'):
            actual, = checks.frames(path / name)
            expected = list(checks.frames(directory / name))[-1]
            require_metrics(checks.compare_frame(actual, expected, 'restart:' + name,
                                                 (1e-6, 2e-5), continuation=True))

    def checked(self, case, kind, p, directory, target_p):
        info = self.execute(case, kind, p, directory)
        if case.kind in NEGATIVE:
            return info
        checks.check_files(case, directory, target_p)
        if 'split' in case.spec:
            self.restart(case, kind, p, directory)
        if case.repeat and self.args.repeats > 1:
            for i in range(2, self.args.repeats + 1):
                repeat = directory / f'repeat-{i}'
                self.execute(case, kind, p, repeat)
                checks.check_files(case, repeat, target_p)
                require_metrics(checks.compare_outputs(case, repeat, directory))
            info['repeats'] = self.args.repeats
        return info

    def reference(self, case, p, digest):
        key = (case.name, digest)
        if key not in self.references:
            path = self.root / case.name / ('single-' + digest[:12])
            self.references[key] = None
            self.checked(case, 'single', 1, path, p)
            self.references[key] = path
            return path
        directory = self.references[key]
        exact(directory, 'The single-GPU reference failed')
        if case.verify:
            case.verify(directory, p)
        return directory

    def compare(self, case, kind, p, record):
        digest = self.fingerprint(case)
        record['input_sha256'] = digest
        directory = self.root / case.name / f'{kind}-{p}'
        if case.kind in NEGATIVE:
            record.update(self.execute(case, kind, p, directory))
            return
        ref = self.reference(case, p, digest)
        record['reference'] = str(ref.relative_to(self.root))
        record.update(self.checked(case, kind, p, directory, p))
        if case.kind != 'replica':
            metrics = checks.compare_outputs(case, directory, ref)
            record['metrics'] = metrics
            require_metrics(metrics)
            other = self.controls.get((case.name, 'logical', p))
            if kind == 'physical' and other:
                exact(other[1] == ref, 'Logical and physical inputs differ')
                comparison = checks.compare_outputs(case, directory, other[2])
                record['vs_logical'] = comparison
                require_metrics(comparison)
        if 'control' in case.spec:
            control = self.controls.get((case.spec['control'], kind, p))
            exact(control, f"Missing valid control {case.spec['control']}")
            other, base, current = control
            for path, target in ((ref, base), (directory, current)):
                if 'compare_control' in case.spec:
                    case.spec['compare_control'](path, target)
                else:
                    common = [f for f in case.outputs if f in other]
                    require_metrics(checks.compare_outputs(case, path, target, common))
        self.controls[case.name, kind, p] = (case.outputs, ref, directory)
