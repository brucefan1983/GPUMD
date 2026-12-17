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

"""Fixed-frame classical potentials on one GPU, with two emulated x slabs."""

import argparse
from collections import namedtuple
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys

import cases
from checks import CheckError, buffered_cell_size, check_run, exact, metric

REPO = Path(__file__).resolve().parents[3]
FIXTURES = 'tests/regression/gpumd/fixtures/potentials/'
FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
BCC = [(0, 0, 0), (.5, .5, .5)]
DIAMOND = [(i + s, j + s, k + s) for i, j, k in FCC for s in (0, .25)]
MASS = {'Ar': 39.948, 'C': 12.011, 'Si': 28.085, 'Cu': 63.546, 'Ni': 58.6934, 'Ta': 180.948}
Model = namedtuple('Model', 'file header label basis lattice cutoff')
MODELS = {
    'lj': Model(FIXTURES + 'neighbor_alias_lj.txt', 'lj 1 Ar', 'LJ', FCC, 1.70, 2.0),
    'tersoff1988': Model(FIXTURES + 't10_tersoff1988.txt', 'tersoff_1988 1 C',
                        'Tersoff', DIAMOND, 3.567, 2.1),
    'tersoff1989': Model('potentials/tersoff/Si_Tersoff_1989.txt', 'tersoff_1989 1 Si',
                        'Tersoff', DIAMOND, 5.431, 3.0),
    'sw': Model('potentials/sw/Si_Stillinger_1985.txt', 'sw 1 Si',
                'SW', DIAMOND, 5.431, 2.0951 * 1.80),
    'eam_zhou': Model('potentials/eam/Cu_Zhou_2004.txt', 'eam_zhou_2004 1 Cu',
                      'EAM', FCC, 3.615, 5.0),
    'eam_dai': Model('potentials/eam/Cu_Dai_2006.txt', 'eam_dai_2006 1 Cu',
                     'EAM', FCC, 3.615, 4.32),
    'eam_alloy': Model('potentials/eam/CuNi.eam.alloy', 'eam/alloy 2 Cu Ni',
                       'EAM/Alloy', FCC, 3.575, 5.715751993501819),
    'adp': Model('potentials/adp/Ta.adp.txt', 'adp 1 Ta', 'ADP', BCC, 3.31, 6.15095897),
}
# The LJ and EAM kernels sum in FP32, in local neighbor order. For FP64
# kernels use the same fixed-frame bounds as the targeted MEAM tests.
FP32 = {'potential': (5e-5, 0), 'force': (5e-5, 2e-5), 'virial': (5e-5, 2e-5)}
FP64 = {'potential': (2e-8, 1e-8), 'force': (2e-8, 1e-8), 'virial': (5e-8, 1e-8)}


def crystal(model):
    rng = random.Random(1906)
    width = buffered_cell_size(model.cutoff + 1.)
    dims = [math.ceil(n * width / model.lattice) for n in (22, 6, 6)]
    lengths = [n * model.lattice for n in dims]
    bins = math.floor(lengths[0] / width)
    exact(bins // 2 >= 8 and min(lengths) > 4 * width, 'Insufficient periodic extent')
    cut = (bins // 2) * width
    species = model.header.split()[2:]
    atoms = []
    for cell in product(*(range(n) for n in dims)):
        for offset in model.basis:
            element = rng.choice(species)
            pos = [(i + s + .07 + rng.uniform(-.006, .006)) * model.lattice
                   for i, s in zip(cell, offset)]
            atoms.append([element, pos, [rng.gauss(0, .001) for _ in range(3)], MASS[element]])
    cases.prepare_atoms(atoms, rng)
    exact(set(a[0] for a in atoms) == set(species), 'Missing species')
    # SlabGrid::boundary and find_partition_cell_id wrap the last partial bin.
    slabs = [[], []]
    for i, (_, pos, _, _) in enumerate(atoms):
        owner = int(math.floor(pos[0] / width) % bins >= bins // 2)
        slabs[owner].append(i)
    # Require a pair well inside the physical cutoff across the internal cut.
    # Neither a skin-only pair nor a pair across the periodic seam qualifies.
    radius = .9 * model.cutoff
    left = [atoms[i][1] for i in slabs[0] if cut - radius < atoms[i][1][0] < cut]
    right = [atoms[i][1] for i in slabs[1] if cut <= atoms[i][1][0] < cut + radius]
    exact(any(sum((x - y)**2 for x, y in zip(a, b)) < radius**2 for a in left for b in right),
          'No interacting pair across the internal x boundary')
    box = [[length if i == j else 0. for j in range(3)] for i, length in enumerate(lengths)]
    print(f'  N={len(atoms)} x bins={bins} cut={cut:.6f} owned={list(map(len, slabs))}', flush=True)
    return {'box': box, 'pbc': (True,) * 3, 'atoms': atoms}, slabs


def check_log(log, model, logical):
    exact(re.findall(r'number of GPUs = (\d+)', log) == ['1'], 'Expected one visible GPU')
    lines = re.findall(r'Using (\d+) logical (\S+) partitions? on GPU (\d+)\.', log)
    exact(lines == ([('2', model.label, '0')] if logical else []),
          f'Unexpected logical partition log for {model.label}: {lines}')
    exact(not re.search(r'Try to use \d+ GPUs|fall(?:ing)? back|fallback', log, re.I),
          'Unexpected physical multi-GPU path or fallback')
    exact(re.findall(r'^Run (\d+) steps\.', log, re.M) == ['1'], 'Expected a single fixed step')
    speeds = re.findall(r'Speed of this run = (\S+) atom\*step/second\.', log)
    exact(len(speeds) == 1 and math.isfinite(float(speeds[0])) and float(speeds[0]) > 0,
          'Missing or invalid run completion')


def execute(args, name, role, model, slabs, initial):
    root = args.output / name
    work = root / role
    work.mkdir()
    for filename in ('potential.txt', 'model.xyz'):
        shutil.copyfile(root / filename, work / filename)
    logical = role == 'logical'
    direction = ' x' if logical else ''
    text = f'potential potential.txt{direction}\ntime_step 0\n' + cases.segment(1, 1, selected=False)
    (work / 'run.in').write_text(text, encoding='utf-8')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS='1')
    env.pop('HIP_VISIBLE_DEVICES', None)
    env.pop('GPUMD_ZHEYONG_PARTITIONS', None)
    if logical:
        env['GPUMD_ZHEYONG_PARTITIONS'] = '2'
    log = work / 'stdout.log'
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([str(getattr(args, role))], cwd=work, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=args.timeout)
    exact(result.returncode == 0, f'exit {result.returncode}')
    check_log(log.read_text(encoding='utf-8', errors='replace'), model, logical)
    spec = dict(name=name, kind='short', times=[0], changing_box=False, selected=False,
                axis=0, partitions=2 if logical else 1)
    # Shared checks validate identity, schema, thermo, energy/virial sums and restart.
    metrics = check_run(work, initial, spec)
    data = cases.only_frame(work / 'state.xyz')['data']
    metrics['fixed_coordinates'] = metric(data['pos'], initial['data']['pos'], 1e-12)
    for key, result in metrics.items():
        exact(not result['exceedances'], f'{key}: {result}')
    for p, indices in enumerate(slabs):
        for key, width in [('potential', 1), ('force', 3), ('virial', 9)]:
            for d in range(width):
                exact(any(abs(data[key][i * width + d]) > 1e-12 for i in indices),
                      f'All-zero {key}[{d}] on slab {p}')
    return data


def run_case(args, name):
    model = MODELS[name]
    root = args.output / name
    root.mkdir()
    shutil.copyfile(REPO / model.file, root / 'potential.txt')
    with (root / 'potential.txt').open(encoding='utf-8') as stream:
        exact(stream.readline().split() == model.header.split(), 'Unexpected potential header')
    state, slabs = crystal(model)
    cases.write_state(root / 'model.xyz', state)
    initial = cases.only_frame(root / 'model.xyz')
    results, failures, metrics = {}, [], {}
    for role in ('single', 'logical', 'baseline'):
        if getattr(args, role) is None:
            continue
        try:
            results[role] = execute(args, name, role, model, slabs, initial)
        except (OSError, ValueError, CheckError, subprocess.TimeoutExpired) as error:
            failures.append(f'{role}: {error} (see {root / role})')
    bounds = FP32 if model.label in ('LJ', 'EAM', 'EAM/Alloy') else FP64
    for new, ref in [('logical', 'single'), ('single', 'baseline'), ('logical', 'baseline')]:
        if new not in results or ref not in results:
            continue
        label = f'{new} vs {ref}'
        row = {key: metric(results[new][key], results[ref][key], *tol)
               for key, tol in bounds.items()}
        metrics[label] = row
        print(f'  {label} max_abs ' + ' '.join(f'{k}={m["max_abs"]:.6g}' for k, m in row.items()),
              flush=True)
        for key, result in row.items():
            if result['exceedances']:
                failures.append(f'{label} {key}: {result}')
    (root / 'metrics.json').write_text(json.dumps({'comparisons': metrics, 'errors': failures},
                                                  indent=2, allow_nan=False) + '\n', encoding='utf-8')
    exact(not failures, '\n'.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'single', 'logical', 'output'):
        parser.add_argument('--' + key, type=Path, required=key != 'baseline')
    parser.add_argument('--device', default='0')
    parser.add_argument('--timeout', type=float, default=300.)
    parser.add_argument('--cases', choices=list(MODELS), nargs='+', default=list(MODELS))
    args = parser.parse_args()
    if not args.device.isdigit() or not (math.isfinite(args.timeout) and args.timeout > 0):
        parser.error('Expected one CUDA device index and a positive timeout')
    if len(set(args.cases)) != len(args.cases):
        parser.error('Duplicate case name')
    for key in ('baseline', 'single', 'logical'):
        path = getattr(args, key)
        if path is not None:
            if not path.is_file() or not os.access(path, os.X_OK):
                parser.error(f'Not executable: {path}')
            setattr(args, key, path.resolve())
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    failed = []
    for name in args.cases:
        print(f'{name} (GPU {args.device}, logical P=2)', flush=True)
        try:
            run_case(args, name)
        except (OSError, ValueError, CheckError) as error:
            failed.append(name)
            print(f'{name} FAIL: {error}', file=sys.stderr, flush=True)
        else:
            print(f'{name} PASS', flush=True)
    print(f'Classical: {len(args.cases) - len(failed)}/{len(args.cases)} passed, failed={failed}')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
