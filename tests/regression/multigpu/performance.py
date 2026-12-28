import math
from pathlib import Path
import statistics

import cases
from checks import exact, thermo_rows
from specs import Case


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
                spec={'steps': [cases.WARMUP, cases.STEPS]}), atoms


def print_results(phase, atoms, results):
    print(f'\n{phase} ({atoms:,} atoms)')
    print(f'{"Mode":<10} {"P":>2} {"Mean atom-step/s":>18} {"CV %":>9} {"Ratio":>9} {"Efficiency %":>14}')
    for row in results:
        efficiency = format(100 * row['efficiency'], '.2f') if 'efficiency' in row else '-'
        print(f"{row['kind']:<10} {row['p']:>2} {row['mean']:>18.6e} {row['cv_percent']:>9.3f} "
              f"{row['ratio']:>8.3f}x {efficiency:>14}")
    print('Ratio uses the single-GPU mean. Only physical runs measure multi-GPU efficiency.', flush=True)


def run(runner, targets, phases):
    variants = [('single', 1), *targets]
    print(f'\nPERFORMANCE ({cases.WARMUP} warmup + {cases.STEPS} measured steps, '
          f'{cases.REPEATS} repeats)', flush=True)
    for index, phase in enumerate(phases):
        case, atoms = benchmark(runner.repo, phase)
        samples = {key: [] for key in variants}
        for i in range(cases.REPEATS):
            order = variants if (index + i) % 2 == 0 else variants[::-1]
            for kind, p in order:
                print(f'  {phase} {kind} P={p} repeat {i + 1}/{cases.REPEATS}', flush=True)
                directory = runner.root / 'performance' / phase / str(i) / f'{kind}-{p}'
                info = runner.execute(case, kind, p, directory)
                rate = performance_rate(directory, (info['rates'], info['elapsed']), atoms)
                samples[kind, p].append((rate, info['elapsed'][1], info['peers']))
        results = []
        for kind, p in variants:
            rates, elapsed, peers = zip(*samples[kind, p])
            mean, cv = rate_stats(rates)
            ratio = mean / results[0]['mean'] if results else 1.0
            row = dict(kind=kind, p=p, samples=list(rates), elapsed=list(elapsed), peers=list(peers),
                       mean=mean, cv_percent=cv, ratio=ratio)
            if kind == 'physical':
                row['efficiency'] = ratio / p
            results.append(row)
        runner.report['performance'].append(dict(phase=phase, atoms=atoms, warmup_steps=cases.WARMUP,
                                                 measured_steps=cases.STEPS, results=results))
        print_results(phase, atoms, results)
