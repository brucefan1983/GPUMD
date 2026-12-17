#!/usr/bin/env python3
"""MEAM full-domain vs partitioned E/F/W, cache/migration, and physical GPU scaling."""

import argparse
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys

import cases
from checks import buffered_cell_size, frames, metric, thermo_rows

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / 'potentials/meam/Ge'
RC = 4.5
CMAX = 2.8
SCREEN_RADIUS = RC * math.sqrt(CMAX * CMAX / (4.0 * (CMAX - 1.0)))
BIN = buffered_cell_size(SCREEN_RADIUS + 1.0)
A = 5.658
BASIS = [(i + s, j + s, k + s) for i, j, k in
         ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))
         for s in (0, .25)]
TOL = {'potential': (2e-8, 1e-8), 'force': (2e-8, 1e-8),
       'virial': (5e-8, 1e-8), 'pos': (1e-8, 0), 'vel': (1e-8, 0)}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def state(box, pbc, atoms, seed):
    rng = random.Random(seed)
    rng.shuffle(atoms)
    for i, atom in enumerate(atoms):
        atom[3] = 72.630 + i * 1e-8
    return {'box': box, 'pbc': pbc, 'atoms': atoms}


def crystal(dims, axis=0, triclinic=False, partial=False, lattice=A):
    box = [[lattice * dims[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
    if triclinic:
        box[1][0], box[2][1] = 1.2, 0.8
    pbc = [True] * 3
    if partial:
        pbc[(axis + 1) % 3] = False
    rng = random.Random(4901)
    atoms = []
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                for basis in BASIS:
                    frac = [(i + s + .05 + rng.uniform(-.015, .015)) / d
                            for i, s, d in zip((ix, iy, iz), basis, dims)]
                    pos = [sum(frac[k] * box[k][j] for k in range(3)) for j in range(3)]
                    vel = [rng.gauss(0, .001) for _ in range(3)]
                    atoms.append(['Ge', pos, vel, 72.630])
    return state(box, pbc, atoms, 1906)


def screening_case(partitions, migration=False):
    length = max(136.0, BIN * (8 * partitions + 5) + 1.e-6)
    box = [[length, 0., 0.], [0., 40., 0.], [0., 0., 40.]]
    bins = math.floor(length / BIN)
    cut = BIN * (bins // max(2, partitions))
    atoms = []
    if migration:
        for x, y, z in ((cut - .32, 10., 8.), (cut - .32, 13., 8.),
                        (cut - .46, 11.5, 10.1)):
            atoms.append(['Ge', [x, y, z], [.6, 0., 0.], 72.630])
    else:
        for boundary in (0., cut):
            for r, t, c, z in ((3.0, .5, 2.0, 8.), (4.45, .83, 2.6, 24.)):
                h = r * math.sqrt(c * t * (1.0 - t))
                x = boundary - .8
                for xx, yy in ((x, 10.), (x, 10. + r), (x + h, 10. + t * r)):
                    atoms.append(['Ge', [xx % length, yy, z], [0., 0., 0.], 72.630])
    return state(box, (True, True, True), atoms, 1907)


def outer_case(partitions):
    length = max(64., BIN * (8 * partitions + 5) + 1.e-6)
    box = [[length, 0., 0.], [0., 25., 0.], [0., 0., 40.]]
    cut = BIN * (math.floor(length / BIN) // partitions)
    h = 1.5 * math.sqrt(2.)
    groups = [
        [(-.2, 10., 5.), (2.7, 10., 5.), (5.9, 10., 4.95)],
        [(.5 - h, 10., 15.), (.5, 8.5, 15.), (.5, 11.5, 15.)],
        [(-.1, 8.5, 25.), (3.9, 8.5, 25.), (3.9, 11.5, 25.), (3.9 + h, 10., 25.)],
    ]
    atoms = [['Ge', [cut + x, y, z], [0., 0., 0.], 72.630]
             for group in groups for x, y, z in group]
    for x, vx in ((-.2, 0.), (2.7, .08), (7.76, -.24)):
        atoms.append(['Ge', [cut + x, 10., 35.], [vx, 0., 0.], 72.630])
    return state(box, (True, True, True), atoms, 1908)


def physical_counts(devices):
    n = len(devices)
    return sorted({1, n} | {p for p in (2, 4, 8) if p <= n})


def log_timing(log, expected_steps, gpu_count, logical=None, real_multi=None):
    require(re.findall(r'number of GPUs = (\d+)', log) == [str(gpu_count)],
            'Unexpected number of visible physical GPUs')
    logical_lines = re.findall(r'Using (\d+) logical MEAM partitions? on GPU 0\.', log)
    real_lines = re.findall(r'Try to use (\d+) GPUs for the MEAM part\.', log)
    require(logical_lines == ([] if logical is None else [str(logical)]),
            'Unexpected logical MEAM partition count: ' + str(logical_lines))
    require(real_lines == ([] if real_multi is None else [str(real_multi)]),
            'Unexpected physical MEAM partition count: ' + str(real_lines))
    steps = [int(x) for x in re.findall(r'^Run (\d+) steps\.', log, re.M)]
    rates = [float(x) for x in re.findall(r'Speed of this run = (\S+) atom\*step/second\.', log)]
    elapsed = [float(x) for x in re.findall(r'Time used for this run = (\S+) second\.', log)]
    require(steps == expected_steps and len(rates) == len(elapsed) == len(steps),
            'Missing or inconsistent completed-run timings')
    require(all(math.isfinite(x) and x > 0 for x in rates + elapsed), 'Invalid timing')
    return rates, elapsed


def execute(args, label, binary, model, text, steps, devices, logical=None, real_multi=None):
    work = args.output / label
    work.mkdir(parents=True, exist_ok=False)
    for filename in ('meam.txt', 'library.meam', 'Ge.meam'):
        shutil.copyfile(MODEL / filename, work / filename)
    cases.write_state(work / 'model.xyz', model)
    (work / 'run.in').write_text(text, encoding='utf-8')
    env = os.environ.copy()
    env.pop('GPUMD_ZHEYONG_PARTITIONS', None)
    env.pop('HIP_VISIBLE_DEVICES', None)
    env['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
    if logical is not None:
        env['GPUMD_ZHEYONG_PARTITIONS'] = str(logical)
    env['OMP_NUM_THREADS'] = '1'
    with (work / 'stdout.log').open('w', encoding='utf-8') as stream:
        try:
            result = subprocess.run([str(binary)], cwd=work, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=args.timeout)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f'{label}: timeout; see {work}/stdout.log') from e
    log = (work / 'stdout.log').read_text(encoding='utf-8', errors='replace')
    require(result.returncode == 0, f'{label}: exit {result.returncode}\n' + '\n'.join(log.splitlines()[-25:]))
    try:
        rates, elapsed = log_timing(log, steps, len(devices), logical, real_multi)
        for step, rate, duration in zip(steps, rates, elapsed):
            require(abs(rate * duration / (len(model['atoms']) * step) - 1) < 1e-4,
                    f'{label}: inconsistent throughput')
    except RuntimeError as e:
        raise RuntimeError(f'{label}: {e}; see {work}/stdout.log') from e
    return work, rates


def run_input(axis, steps, baseline=False, performance=False, warmup=10):
    direction = '' if baseline else ' ' + 'xyz'[axis]
    text = f'potential meam.txt{direction}\n'
    if performance:
        text += (f'time_step 0.1\nensemble nve\nrun {warmup}\n'
                 f'ensemble nve\ndump_thermo {steps}\nrun {steps}\n')
    else:
        dt = 0 if steps == 1 else .1
        text += (f'time_step {dt}\nensemble nve\ndump_thermo 1\n'
                 f'dump_xyz 1 state.xyz precision double mass velocity potential force virial\nrun {steps}\n')
    return text


def compare(reference, candidate, steps, label):
    a = list(frames(reference / 'state.xyz'))
    b = list(frames(candidate / 'state.xyz'))
    require(len(a) == len(b) == steps, f'{label}: missing XYZ frames')
    maxima = {key: 0.0 for key in TOL}
    for step, (x, y) in enumerate(zip(a, b), 1):
        require(x['n'] == y['n'] and x['schema'] == y['schema'], f'{label}: XYZ schema mismatch')
        require(x['data']['species'] == y['data']['species'] and
                x['data']['mass'] == y['data']['mass'], f'{label}: atom order changed')
        for key, width in [('potential', 1), ('force', 3), ('virial', 9), ('pos', 3), ('vel', 3)]:
            require(key in x['schema'] and x['schema'][key][1] == width,
                    f'{label}: missing {key} with width {width}')
            atol, rtol = TOL[key]
            m = metric(y['data'][key], x['data'][key], atol, rtol)
            maxima[key] = max(maxima[key], m['max_abs'])
            require(m['exceedances'] == 0,
                    f'{label}: step {step}, {key}: {m}')
    thermo_rows(reference / 'thermo.out', steps)
    thermo_rows(candidate / 'thermo.out', steps)
    print(f'{label}: ' + ' '.join(f'{k}={v:.3g}' for k, v in maxima.items()) + ' PASS', flush=True)


def compare_case(args, name, model, axis, steps, logical_counts, physical, single=True):
    first = args.devices[:1]
    ref, _ = execute(args, f'{name}/reference', args.baseline, model,
                     run_input(axis, steps, baseline=True), [steps], first)
    if name.startswith('migration_'):
        p = int(name.split('_')[-1])
        cut = BIN * (math.floor(model['box'][0][0] / BIN) // max(2, p))
        final = list(frames(ref / 'state.xyz'))[-1]['data']['pos'][::3]
        require(all(atom[1][0] < cut for atom in model['atoms']) and any(x > cut for x in final),
                f'{name}: intended empty-slab activation did not occur')
    if name.startswith('outer_'):
        start = [a[1] for a in model['atoms']]
        outer = next(i for i, a in enumerate(model['atoms']) if a[2][0] < 0)
        inner = next(i for i, a in enumerate(model['atoms']) if a[2][0] > 0)
        trajectory = [f['data']['pos'] for f in frames(ref / 'state.xyz')]
        final = [trajectory[-1][3*i:3*i+3] for i in range(len(start))]
        motion = max(math.dist(r, pos[3*i:3*i+3]) for pos in trajectory for i, r in enumerate(start))
        require(math.dist(start[outer], start[inner]) > SCREEN_RADIUS + .35 and
                math.dist(final[outer], final[inner]) < RC and motion < .5,
                f'{name}: expected an outer neighbor to enter the cutoff before repartitioning')
    if single:
        out, _ = execute(args, f'{name}/single', args.single, model,
                         run_input(axis, steps), [steps], first)
        compare(ref, out, steps, f'{name} P=1')
    for p in logical_counts:
        out, _ = execute(args, f'{name}/logical-{p}', args.emulated, model,
                         run_input(axis, steps), [steps], first, logical=p)
        compare(ref, out, steps, f'{name} P={p} (emulated)')
    for p in physical:
        if p > 1:
            out, _ = execute(args, f'{name}/physical-{p}', args.single, model,
                             run_input(axis, steps), [steps], args.devices[:p], real_multi=p)
            compare(ref, out, steps, f'{name} P={p} (physical)')


def correctness(args):
    physical = physical_counts(args.devices)
    logical = args.logical
    max_p = max(physical + logical)
    wide = max(24, math.ceil(BIN * (8 * max_p + 6) / A) + 2)
    print('Correctness: max absolute errors E [eV], F [eV/A], W [eV]; all nine W components', flush=True)
    for name, axis, tri, partial in (('ge_x', 0, False, False),
                                     ('ge_y_triclinic', 1, True, False),
                                     ('ge_z_partial_pbc', 2, False, True)):
        dims = [4, 4, 4]
        dims[axis] = wide
        compare_case(args, name, crystal(dims, axis, tri, partial), axis, 1, logical, physical)
    for p in sorted(set(logical + physical) - {1}):
        local = [p] if p in logical else []
        real = [p] if p in physical else []
        compare_case(args, f'screen_{p}', screening_case(p), 0, 1, local, real)
        compare_case(args, f'outer_{p}', outer_case(p), 0, 20, local, real)
        compare_case(args, f'migration_{p}', screening_case(p, migration=True), 0, 20, local, real)
    dense = crystal((math.ceil(wide * A / 3.8), 6, 6), lattice=3.8)
    compare_case(args, 'ge_dense', dense, 0, 1, logical, physical)
    compare_case(args, 'ge_md', crystal((wide, 4, 4)), 0, 20, logical, physical)
    print('MEAM targeted correctness: PASS', flush=True)


def performance(args):
    counts = physical_counts(args.devices)
    min_wide = math.ceil(BIN * (8 * max(counts) + 6) / A) + 2
    for name, dims in [('small', (max(40, min_wide), 6, 6)),
                       ('large', (max(64, min_wide), 12, 12))]:
        model = crystal(dims)
        n = len(model['atoms'])
        configs = [('baseline-1', args.baseline, 1, True)]
        configs += [(f'candidate-{p}', args.single, p, False) for p in counts]
        rates = {label: [] for label, *_ in configs}
        for repeat in range(args.repeats):
            order = configs if repeat % 2 == 0 else configs[::-1]
            for label, binary, p, baseline in order:
                print(f'Benchmark {name} N={n} {label} repeat={repeat + 1}/{args.repeats}', flush=True)
                folder, sample = execute(args, f'perf/{name}/{repeat}/{label}', binary, model,
                                         run_input(0, args.steps, baseline, True, args.warmup),
                                         [args.warmup, args.steps], args.devices[:p],
                                         real_multi=p if p > 1 else None)
                rows = thermo_rows(folder / 'thermo.out', 1)
                require(rows[0][0] >= 0 and rows[0][1] >= 0, 'Unphysical benchmark thermo')
                rates[label].append(sample[-1])
        means = {k: statistics.mean(v) for k, v in rates.items()}
        print(f'\nPERFORMANCE {name}: {n} atoms; {args.warmup} warmup + {args.steps} steps; {args.repeats} repeats')
        print('configuration          atom-step/s     CV%    vs old 1GPU   vs new 1GPU    efficiency')
        for label, _, p, _ in configs:
            mean = means[label]
            cv = 100 * statistics.stdev(rates[label]) / mean if args.repeats > 1 else 0.
            print(f'{label:20s} {mean:13.6e} {cv:7.3f} {mean/means["baseline-1"]:12.4f} '
                  f'{mean/means["candidate-1"]:12.4f} {mean/means["candidate-1"]/p:12.4f}')
        print(flush=True)
    if len(args.devices) == 1:
        print('Only one physical GPU visible: multi-GPU scaling NOT_RUN; single-GPU overhead measured.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'single', 'emulated', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--devices', required=True)
    parser.add_argument('--logical', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--mode', choices=['correctness', 'performance', 'all'], default='all')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=900.)
    args = parser.parse_args()
    args.devices = [x.strip() for x in args.devices.split(',')]
    args.output = args.output.resolve()
    for key in ('baseline', 'single', 'emulated'):
        p = getattr(args, key).resolve()
        require(p.is_file() and os.access(p, os.X_OK), f'Not executable: {p}')
        setattr(args, key, p)
    require(1 <= len(args.devices) <= 16 and len(set(args.devices)) == len(args.devices)
            and all(x and not x.startswith('-') for x in args.devices), 'Invalid physical devices')
    require(len(set(args.logical)) == len(args.logical) and all(1 <= p <= 16 for p in args.logical),
            'Invalid logical partitions')
    require(min(args.steps, args.warmup, args.repeats) > 0 and args.timeout > 0, 'Invalid timing settings')
    require((MODEL / 'Ge.meam').is_file(), 'Ge MEAM model missing')
    params = (MODEL / 'Ge.meam').read_text()
    require(re.search(r'^rc\s*=\s*4\.5\s*$', params, re.M) is not None and
            re.search(r'^Cmax\(1,1,1\)\s*=\s*2\.80\s*$', params, re.M) is not None,
            'Ge model cutoff/screening bound changed; update the test geometry')
    if args.mode != 'performance':
        correctness(args)
    if args.mode != 'correctness':
        performance(args)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print('ERROR:', error, file=sys.stderr, flush=True)
        sys.exit(1)
