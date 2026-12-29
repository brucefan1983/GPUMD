#!/usr/bin/env python3
# Copyright 2017 Zheyong Fan and GPUMD development team
# This file is part of GPUMD.
# GPUMD is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# GPUMD is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
# You should have received a copy of the GNU Lesser General Public License
# along with GPUMD. If not, see <https://www.gnu.org/licenses/>.
# Major contributors: Zheyong Fan (NEP multi-GPU release tests).

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import advanced
import cases
from checks import CheckError, exact
import dispatch
import geometry
import integrators
import long_range
import measurements
import performance
import potentials
import spin
from runner import REPO, Runner, devices
from common.runtime import find_executable


MODULES = (cases, geometry, potentials, advanced, long_range, spin, integrators, measurements, dispatch)
FEATURES = ('netcdf', 'plumed', 'long')


def catalogue(p=2, names=None):
    result = {}
    for module in MODULES:
        items = module.cases(REPO, p, names) if module is cases else module.cases(REPO, p)
        for case in items:
            if names is not None and case.name not in names:
                continue
            exact(case.name not in result, f'Duplicate case: {case.name}')
            result[case.name] = case
    return result


def selection(value, choices, label):
    if value is None:
        return []
    values = value.split(',')
    exact(len(set(values)) == len(values), f'Duplicate {label}: {value}')
    invalid = set(values) - set(choices)
    exact(not invalid, f'Unknown {label}: {sorted(invalid)}')
    return values


def arguments(argv):
    parser = argparse.ArgumentParser(description='GPUMD partition correctness and performance checks')
    parser.add_argument('--mode', choices=('quick', 'full', 'performance', 'correctness', 'all'), default='quick')
    parser.add_argument('--execution', choices=('logical', 'physical', 'both'), default='logical')
    parser.add_argument('--backend', choices=('cuda', 'hip'), default='cuda')
    parser.add_argument('--devices', '--device', help='visible device list in runtime order')
    parser.add_argument('--single', type=Path, help='ordinary gpumd executable')
    parser.add_argument('--zheyong', type=Path, default=REPO / 'src_multigpu/gpumd')
    parser.add_argument('--partitions', help='comma-separated counts, e.g. 2,3,4')
    parser.add_argument('--group', help='comma-separated case groups')
    parser.add_argument('--case', help='comma-separated case names')
    parser.add_argument('--features', help='opt in to netcdf,plumed,long')
    parser.add_argument('--phase', choices=('solid', 'water', 'both'), default='both')
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--repeats', type=int, default=2, help='executions for repeatability checks')
    parser.add_argument('--list', action='store_true', help='list available cases without a GPU')
    parser.add_argument('--report', type=Path, help='JSON report path')
    parser.add_argument('--work-dir', type=Path, help='parent directory for isolated run files')
    parser.add_argument('--keep', action='store_true', help='keep successful run files too')
    parser.add_argument('--fail-fast', action='store_true')
    args = parser.parse_args(argv)
    if args.list:
        return args
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.repeats < 1:
        parser.error('timeout and repeats must be positive')
    if args.mode == 'performance' and any(v is not None for v in (args.case, args.group, args.features)):
        parser.error('Use --phase to select a benchmark')
    if args.mode == 'correctness':
        args.mode = 'full'
    args.devices = devices(args.backend, args.devices)
    args.features = selection(args.features, FEATURES, 'features')
    args.partitions = [int(x) for x in selection(args.partitions, map(str, range(1, 9)), 'partitions')]
    if args.partitions and 1 in args.partitions:
        exact(args.execution != 'physical' and args.mode != 'performance',
              'P=1 is only available for logical correctness checks')
    if not args.single:
        args.single = Path(find_executable(REPO, 'gpumd'))
    return args


def execution_modes(args):
    modes = []
    if args.execution != 'physical':
        modes.append('logical')
    if args.execution != 'logical':
        exact(len(args.devices) >= 2, 'Physical mode requires at least two GPUs')
        exact(not any(p > len(args.devices) for p in args.partitions),
              'Requested partition count exceeds visible physical GPUs')
        modes.append('physical')
    return modes


def plan(args, catalogue, modes, skipped):
    names = selection(args.case, catalogue, 'cases')
    groups = selection(args.group, (case.group for case in catalogue.values()), 'groups')
    selected = set()
    for name, case in catalogue.items():
        if names and name not in names or groups and case.group not in groups:
            continue
        if not (names or groups) and args.mode == 'quick' and not case.quick:
            continue
        if case.feature and case.feature not in args.features:
            exact(name not in names, f'{name} requires --features {case.feature}')
            skipped.append(f'{name}: enable {case.feature}')
            continue
        selected.add(name)
        if 'control' in case.spec:
            selected.add(case.spec['control'])
    tasks = {}
    for name, case in catalogue.items():
        if name not in selected:
            continue
        for mode in modes:
            if case.kind == 'invalid_count' and mode == 'physical':
                skipped.append(f'{name} physical: logical environment only')
                continue
            limit = len(args.devices) if mode == 'physical' else 8
            if args.partitions:
                counts = args.partitions
            else:
                counts = case.partitions
                if args.mode == 'quick' and not (names or groups):
                    counts = (2,) if 2 in counts else (counts[0],)
                counts = list(dict.fromkeys(min(p, limit) for p in counts))
            chosen = [p for p in counts if case.minimum <= p <= case.maximum and
                      (mode != 'physical' or p > 1)]
            if not chosen:
                skipped.append(f'{name} {mode}: no applicable partition count')
            for p in chosen:
                tasks.setdefault(p, {}).setdefault(name, []).append(mode)
    exact(tasks, 'No applicable correctness checks selected')
    missing = set(names) - {name for table in tasks.values() for name in table}
    exact(not missing, f'No applicable target for requested cases: {sorted(missing)}')
    executions = {mode for table in tasks.values() for requested in table.values() for mode in requested}
    exact(executions == set(modes), f'No checks for requested execution: {sorted(set(modes) - executions)}')
    missing = set(args.partitions) - tasks.keys()
    exact(not missing, f'No checks for requested partition counts: {sorted(missing)}')
    return tasks


def benchmark_targets(args, modes):
    targets = []
    for mode in modes:
        counts = args.partitions or (range(2, len(args.devices) + 1) if mode == 'physical' else (2, 3, 4, 8))
        targets.extend((mode, p) for p in counts if p > 1)
    exact(targets, 'Performance requires at least two partitions')
    return targets


def run_cases(runner, tasks, base):
    passed = True
    for p in sorted(tasks):
        selected = tasks[p]
        models = base if p == 2 or set(selected) == {'si_x'} else catalogue(p, selected)
        exact(set(selected) <= models.keys(), f'Missing cases at P={p}')
        for name, modes in selected.items():
            case = models[name]
            for mode in modes:
                item = dict(name=name, group=case.group, kind=case.kind, execution=mode, p=p)
                runner.report['checks'].append(item)
                start = time.monotonic()
                try:
                    runner.compare(case, mode, p, item)
                    item['status'] = 'PASS'
                except (CheckError, AssertionError, OSError, ValueError, IndexError, KeyError,
                        ArithmeticError, subprocess.SubprocessError) as error:
                    passed = False
                    item['status'] = 'FAIL' if isinstance(error, (CheckError, AssertionError)) else 'ERROR'
                    item['error'] = str(error)
                item['seconds'] = round(time.monotonic() - start, 3)
                print(f"{name:<34} {mode:<9} P={p} {item['status']}", flush=True)
                if 'error' in item:
                    print(item['error'], flush=True)
                    if runner.args.fail_fast:
                        return False
    return passed


def describe(base):
    for case in base.values():
        sizes = ','.join(map(str, case.partitions))
        print(f'{case.group:<15} {case.name:<34} P={sizes:<16} {case.kind:<14} {case.feature}')
    print(f'{len(base)} cases, {sum(c.quick for c in base.values())} quick')


def revision():
    if not shutil.which('git'):
        return None
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True)
    return result.stdout.strip() if not result.returncode else None


def main(argv=None):
    try:
        args = arguments(argv)
        if args.list:
            describe(catalogue())
            return 0
        skipped = []
        modes = execution_modes(args)
        targets = benchmark_targets(args, modes) if args.mode in ('all', 'performance') else []
        phases = list(cases.PERFORMANCE) if args.phase == 'both' else [args.phase]
        if args.mode == 'performance':
            base = {'si_x': cases.silicon_case(REPO, 'x')}
            tasks = {}
        else:
            base = catalogue()
            tasks = plan(args, base, modes, skipped)
        for mode, p in targets:
            checks = tasks.setdefault(p, {}).setdefault('si_x', [])
            if mode not in checks:
                checks.append(mode)
        if args.work_dir:
            args.work_dir.mkdir(exist_ok=True, parents=True)
        root = Path(tempfile.mkdtemp(prefix='gpumd-partitions-', dir=args.work_dir)).resolve()
    except (CheckError, OSError, ValueError, RuntimeError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    report_path = args.report or root.parent / (root.name + '.json')
    report = dict(mode=args.mode, execution=args.execution, backend=args.backend, devices=args.devices,
                  features=args.features, executables={}, checks=[], skipped=skipped, performance=[],
                  planned=sum(len(v) for table in tasks.values() for v in table.values()), status='ERROR')
    if targets:
        report['performance_summary'] = performance.summary(targets, phases)
    print(f'GPUMD {args.mode} | {args.backend} devices {",".join(args.devices)} | work {root}')
    for reason in skipped:
        print('SKIP', reason)
    try:
        report['revision'] = revision()
        runner = Runner(root, args, modes, report)
        if targets and args.mode == 'performance':
            print('Performance preflight only. Full correctness suite NOT_RUN.')
        ok = run_cases(runner, tasks, base)
        if ok and targets:
            performance.run(runner, targets, phases)
            totals = report['performance_summary']
            exact(totals['PASS'] == totals['planned'], 'Incomplete performance run')
        report['status'] = 'PASS' if ok else 'FAIL'
    except (KeyboardInterrupt, Exception) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(report['error'], file=sys.stderr)
    finally:
        totals = Counter(row.get('status', 'ERROR') for row in report['checks'])
        totals['NOT_RUN'] = report['planned'] - len(report['checks'])
        report['summary'] = dict(totals)
        print(f"Correctness {totals['PASS']} passed, {totals['FAIL']} failed, {totals['ERROR']} errors, "
              f"{len(skipped)} skipped, {totals['NOT_RUN']} not run")
        if targets:
            samples = report['performance_summary']
            print(f"Performance {samples['PASS']}/{samples['planned']} samples passed, "
                  f"{samples['FAIL']} failed, {samples['NOT_RUN']} not run")
        else:
            print('Performance NOT_RUN')
        for mode in ('logical', 'physical'):
            rows = [r for r in report['checks'] if r['execution'] == mode]
            counts = sorted({r['p'] for r in rows if r.get('partitions') and r.get('status') == 'PASS'})
            print(f'{mode}: successful distributed P={counts or "NOT_RUN"}')
        peer_modes = {link[1] for row in report['checks'] for link in row.get('peers', [])}
        print(f'Peer access reported: {sorted(peer_modes) or "NOT_OBSERVED"}')
        report_path.parent.mkdir(exist_ok=True, parents=True)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print('Report:', report_path.resolve())
        if args.keep or report['status'] != 'PASS':
            print('Retained run files:', root)
        else:
            shutil.rmtree(root)
        print(f"===== GPUMD {args.mode} | {args.execution} | {report['status']} =====")
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
