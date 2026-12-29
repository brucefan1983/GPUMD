import math
from pathlib import Path
import shutil
import statistics
import subprocess
import threading

import cases
from checks import exact, thermo_rows
from specs import Case


class DeviceMemory:
    def __init__(self, backend, count):
        self.count = count
        self.peak = {}
        self.samples = 0
        self.finished = threading.Event()
        self.thread = None
        self.reason = ''
        if backend != 'cuda':
            self.reason = 'Process memory sampling requires CUDA and nvidia-smi'
        elif not shutil.which('nvidia-smi'):
            self.reason = 'nvidia-smi unavailable'

    def update(self, pid, output):
        readings = {}
        for line in output.splitlines():
            fields = [s.strip() for s in line.split(',')]
            if fields[0] != str(pid):
                continue
            _, uuid, mib = fields
            if not uuid.startswith('GPU-') or uuid in readings or not mib.isdecimal():
                raise ValueError('Missing or ambiguous process memory reading')
            readings[uuid] = int(mib)
        if readings:
            self.samples += 1
            for uuid, mib in readings.items():
                self.peak[uuid] = max(mib, self.peak.get(uuid, 0))

    def poll(self, pid):
        command = ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory',
                   '--format=csv,noheader,nounits']
        try:
            while not self.finished.is_set():
                result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=3)
                self.update(pid, result.stdout)
                self.finished.wait(.5)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.reason = str(error)

    def start(self, pid):
        if not self.reason:
            self.thread = threading.Thread(target=self.poll, args=(pid,))
            self.thread.start()

    def stop(self):
        self.finished.set()
        if self.thread and self.thread.ident is not None:
            self.thread.join()

    def result(self):
        reason = self.reason
        if not reason and (len(self.peak) != self.count or not all(self.peak.values())):
            reason = f'Expected positive per-process readings on {self.count} devices'
        return dict(status='UNAVAILABLE' if reason else 'SAMPLED', reason=reason,
                    samples=self.samples, peak_mib=self.peak)


def performance_rate(directory, timing, atoms):
    rows = thermo_rows(Path(directory) / 'thermo.out', 1)
    exact(0 <= rows[0][0] < 10000 and rows[0][1] >= 0,
          'Unphysical benchmark temperature or kinetic energy')
    exact(not (Path(directory) / 'state.xyz').exists(), 'Unexpected benchmark trajectory')
    rates, elapsed = timing
    exact(len(rates) == len(elapsed) == 2 and
          all(math.isfinite(x) and x > 0 for values in timing for x in values),
          'Expected warmup and measured run timings')
    expected = atoms * cases.STEPS / elapsed[1]
    exact(math.isclose(rates[1], expected, rel_tol=1e-4), 'Inconsistent atom-step/s timing')
    return rates[1]


def rate_stats(rates):
    exact(len(rates) == cases.REPEATS and all(math.isfinite(r) and r > 0 for r in rates),
          'Expected three finite, positive throughput samples')
    mean = statistics.mean(rates)
    return mean, 100 * statistics.stdev(rates) / mean


def benchmark(repo, phase):
    state = cases.water(repo, (1, 1, 1)) if phase == 'water' else cases.crystal()
    files = {'model.xyz': cases.state_text(state), 'potential.txt': repo / cases.POTENTIAL,
             'run.in': cases.performance(phase)}
    atoms = len(state['atoms']) * math.prod(cases.PERFORMANCE[phase])
    return Case(phase, 'performance', files, outputs=('thermo.out',),
                spec={'atoms': atoms}), atoms


def print_results(phase, atoms, results):
    print(f'\n{phase} ({atoms:,} atoms)')
    print(f'{"Mode":<10} {"P":>2} {"Mean atom-step/s":>18} {"CV %":>9} {"Ratio":>9} {"Efficiency %":>14}')
    for row in results:
        efficiency = format(100 * row['efficiency'], '.2f') if 'efficiency' in row else '-'
        print(f"{row['kind']:<10} {row['p']:>2} {row['mean']:>18.6e} {row['cv_percent']:>9.3f} "
              f"{row['ratio']:>8.3f}x {efficiency:>14}")
        print('  Peer access', row['peer_access'] or 'NOT_OBSERVED')
        print('  Sampled process peak (MiB)', row['peak_mib'] or 'UNAVAILABLE')
        for reason in sorted({m['reason'] for m in row['memory'] if m['reason']}):
            print('  Memory UNAVAILABLE', reason)
    print('Ratio uses the single-GPU mean. Only physical runs measure multi-GPU efficiency.', flush=True)


def summary(targets, phases):
    planned = (len(targets) + 1) * len(phases) * cases.REPEATS
    return dict(planned=planned, PASS=0, FAIL=0, NOT_RUN=planned)


def run(runner, targets, phases):
    variants = [('single', 1), *targets]
    totals = runner.report.setdefault('performance_summary', summary(targets, phases))
    print(f'\nPERFORMANCE ({cases.WARMUP} warmup + {cases.STEPS} measured steps, '
          f'{cases.REPEATS} repeats)', flush=True)
    for index, phase in enumerate(phases):
        case, atoms = benchmark(runner.repo, phase)
        rows = {(kind, p): dict(kind=kind, p=p, samples=[], elapsed=[], peers=[], memory=[])
                for kind, p in variants}
        runner.report['performance'].append(dict(phase=phase, atoms=atoms, warmup_steps=cases.WARMUP,
                                                 measured_steps=cases.STEPS, input_sha256=runner.fingerprint(case),
                                                 results=list(rows.values())))
        for i in range(cases.REPEATS):
            order = variants if (index + i) % 2 == 0 else variants[::-1]
            for kind, p in order:
                print(f'  {phase} {kind} P={p} repeat {i + 1}/{cases.REPEATS}', flush=True)
                directory = runner.root / 'performance' / phase / str(i) / f'{kind}-{p}'
                monitor = DeviceMemory(runner.args.backend, p if kind == 'physical' else 1)
                row = rows[kind, p]
                totals['NOT_RUN'] -= 1
                try:
                    info = runner.execute(case, kind, p, directory, monitor)
                    rate = performance_rate(directory, (info['rates'], info['elapsed']), atoms)
                    row['samples'].append(rate)
                    row['elapsed'].append(info['elapsed'][1])
                    row['peers'].append(info['peers'])
                    row['memory'].append(monitor.result())
                    totals['PASS'] += 1
                except (KeyboardInterrupt, Exception) as error:
                    totals['FAIL'] += 1
                    row['error'] = str(error)
                    raise
        for (kind, p), row in rows.items():
            mean, cv = rate_stats(row['samples'])
            ratio = mean / rows['single', 1]['mean'] if kind != 'single' else 1.0
            peers = sorted({mode for matrix in row['peers'] for _, mode, _ in matrix})
            row.update(mean=mean, cv_percent=cv, ratio=ratio, peer_access=peers)
            if kind == 'physical':
                row.update(speedup=ratio, efficiency=ratio / p)
            memory = row['memory']
            devices = memory[0]['peak_mib'].keys()
            if all(m['status'] == 'SAMPLED' and m['peak_mib'].keys() == devices for m in memory):
                row['peak_mib'] = {gpu: max(m['peak_mib'][gpu] for m in memory) for gpu in devices}
            else:
                row['peak_mib'] = None
        print_results(phase, atoms, rows.values())
