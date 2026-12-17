#!/usr/bin/env python3
"""Compare fixed-topology Molecular calculations on one domain and on slabs."""

import argparse
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import cases
from checks import (CheckError, buffered_cell_size, check_identity, exact, frames,
                    header, lattice, metric, numbers, thermo_rows)

FIXTURES = Path(__file__).resolve().parents[1] / 'gpumd/fixtures/molecular'
GROUPS = ('bond', 'chain', 'improper', 'ewald', 'pppm', 'migration')
SCHEMA = {'species': ('S', 1), 'pos': ('R', 3), 'mass': ('R', 1), 'charge': ('R', 1),
          'vel': ('R', 3), 'force': ('R', 3), 'potential': ('R', 1),
          'virial': ('R', 9), 'group': ('I', 1)}
BOND = """molecular 1 C
cutoff 7
types 1
0 C
pairs 1
0 0 1 0
bond_types 1
0 2 9.5
"""


@dataclass
class Case:
    name: str
    axis: int
    lengths: list
    atoms: list
    ff: str
    top: str
    steps: int = 1
    resize: bool = False


def fixture(name):
    data = cases.only_frame(FIXTURES / (name + '.xyz'))['data']
    atoms = []
    for i, symbol in enumerate(data['species']):
        pos = list(data['pos'][3*i:3*i+3])
        vel = [.0004 * (i + 1), -.0007 + .0002 * i, .0003 * (1 - i)]
        atoms.append([symbol, pos, vel, data['mass'][i]])
    return atoms, (FIXTURES / (name + '.ff')).read_text(), (FIXTURES / (name + '.top')).read_text()


def bond_case(p, moving=False):
    lengths = [32 * p + .01, 24., 24.]
    if not moving:
        atoms = [['C', [x, 6., 6.], [.001, 0., 0.], 12.011] for x in (31., 41.)]
        return Case('bond', 0, lengths, atoms, BOND, 'atoms 2\n0 0\n0 0\nbonds 1\n0 1 0\n')
    # Both dimers start in slab zero. One crosses the first cut, the other crosses x=0.
    atoms = [['C', [x, y, 6.], [v, 0., 0.], 12.011]
             for x, y, v in ((21.17, 6., .05), (1.28, 17., -.05),
                             (31.17, 6., .05), (11.28, 17., -.05))]
    top = 'atoms 4\n' + '0 0\n' * 4 + 'bonds 2\n0 2 0\n1 3 0\n'
    return Case('migration', 0, lengths, atoms, BOND, top, steps=512)


def chain_cases(p):
    for split, weights in enumerate(('0 1', '0.5 0.5', '1 0'), 1):
        atoms, ff, top = fixture('chain')
        cut = 30.
        offset = cut - .5 * (atoms[split-1][1][0] + atoms[split][1][0])
        for atom in atoms:
            atom[1][0] += offset
        atoms[0][1][1] += .04
        top = top.replace('0 3 0.5 0.5', '0 3 ' + weights)
        yield Case(f'chain_{split}_{4-split}', 0, [30*p + .1, 24., 24.], atoms, ff, top)

    # Atom 3 is outside slab zero's two ghost bins. Require it through
    # independent topology lists, as well as two lists sharing one partner.
    atoms, ff, charged = fixture('chain')
    ff = ff.replace('cutoff 9', 'cutoff 2.5')
    top = 'atoms 4\n' + '0 0\n' * 4 + charged[charged.index('bonds '):]
    for atom, pos in zip(atoms, ([17.3, 5., 5.], [18.6, 5.8, 5.],
                                 [19.9, 5., 5.], [21.2, 5., 5.8])):
        atom[1] = pos
    chain = Case('chain_extra', 0, [17.5*p + .1, 16., 16.], atoms, ff, top)
    yield chain
    proper = 'dihedrals 1\n0 1 2 3 0\n'
    no_14 = top.replace('special_pairs 6', 'special_pairs 5').replace('0 3 0.5 0.5', '')
    yield replace(chain, name='chain_proper_only', top=no_14)
    yield replace(chain, name='chain_special_only', top=charged.replace(proper, ''))
    yield replace(chain, name='chain_angle_only',
                  top=no_14.replace(proper, '').replace('0 1 2 0\n', '0 1 3 0\n'))


def improper_case(p, remote=False):
    atoms, ff, top = fixture('improper')
    length = 21*p + .1
    atoms[1][1][0] = length - 8. if remote else length - .7
    name = 'improper_extra' if remote else 'improper'
    return Case(name, 0, [length, 18., 18.], atoms, ff, top)


def water_case(p, mode):
    atoms, ff, top = fixture('spcfw')
    axis = p - 2
    lengths = [20., 20., 20.]
    lengths[axis] = 24*p + .1
    for i, (_, pos, _, _) in enumerate(atoms):
        _, y, z = pos
        pos[axis] = 24. + (y - 5.) + (-.8 if i < 3 else .4)
        pos[(axis + 1) % 3] = 6. if i < 3 else 9.2
        pos[(axis + 2) % 3] = z
    ff = ff.replace('pppm 0.2\n', 'pppm 0.5\n' if mode == 'pppm' else '')
    return Case(mode, axis, lengths, atoms, ff, top, resize=(mode == 'pppm'))


def suite(p, groups):
    if 'bond' in groups:
        yield bond_case(p)
    if 'chain' in groups:
        yield from chain_cases(p)
    if 'improper' in groups:
        yield improper_case(p)
        yield improper_case(p, True)
    for mode in ('ewald', 'pppm'):
        if mode in groups:
            yield water_case(p, mode)
    if 'migration' in groups:
        yield bond_case(p, True)


def write_inputs(directory, case, explicit_axis):
    directory.mkdir(parents=True)
    box = [[v if i == j else 0. for i in range(3)] for j, v in enumerate(case.lengths)]
    cases.write_state(directory / 'model.xyz', dict(box=box, pbc=[True]*3, atoms=case.atoms))
    (directory / 'forcefield.in').write_text(case.ff)
    (directory / 'topology.in').write_text(case.top)
    direction = ' ' + 'xyz'[case.axis] if explicit_axis else ''
    text = f'potential forcefield.in topology.in{direction}\n'
    for delta in ((0, 8, -8) if case.resize else (0,)):
        if delta:
            change = [0, 0, 0]
            change[case.axis] = delta
            text += 'change_box ' + ' '.join(map(str, change)) + '\n'
        text += (f'time_step {0.5 if case.steps > 1 else 0}\nensemble nve\n'
                 'compute 0 1 1 jp jk\ndump_thermo 1\n'
                 'dump_xyz 1 state.xyz precision double mass velocity potential force virial '
                 f'charge group_labels\nrun {case.steps}\n')
    (directory / 'run.in').write_text(text)


def check(label, actual, reference, atol=0., rtol=0.):
    m = metric(actual, reference, atol, rtol)
    if m['exceedances']:
        raise CheckError(f'{label}: {m}')
    return m['max_abs']


def check_observables(frame, row, line, step):
    # compute.out stores all groups for each Cartesian component, in natural units.
    data = frame['data']
    groups = int(max(data['group'])) + 1
    out = [0.] * (6 * groups)
    kinetic = 0.
    for i, group in enumerate(data['group']):
        v = [x * 10.18051 for x in data['vel'][3*i:3*i+3]]
        ke = .5 * data['mass'][i] * sum(x*x for x in v)
        kinetic += ke
        e = data['potential'][i] + ke
        for d in range(3):
            offset = 9*i + 3*d
            out[d*groups + int(group)] += sum(data['virial'][offset+k] * v[k] for k in range(3))
            out[(d+3)*groups + int(group)] += e * v[d]
    data['heat'] = numbers(line.split(), 'compute.out')
    check(f'frame {step} jp/jk', data['heat'], out, 1e-9, 1e-6)
    check('kinetic energy', [kinetic], [row[1]], 1e-8, 1e-8)
    check('temperature', [2 * kinetic / (3 * frame['n'] * 8.617343e-5)], [row[0]], 1e-5, 1e-8)
    potential = math.fsum(data['potential'])
    check('total energy in XYZ', header(frame, 'energy', 1), [potential], 1e-8)
    check('potential energy', [row[2]], [potential], 1e-8, 1e-9)
    total = header(frame, 'virial', 9)
    upper = (0, 1, 2, 4, 5, 8)
    check('total virial', [total[d] for d in upper],
          [math.fsum(data['virial'][d::9]) for d in upper], 1e-8)


def read_results(directory, case):
    initial = cases.only_frame(directory / 'model.xyz')
    n = initial['n']
    charge = [float(line.split()[1]) for line in case.top.splitlines()[1:n+1]]
    charge = struct.unpack(f'{n}f', struct.pack(f'{n}f', *charge))
    result = list(frames(directory / 'state.xyz'))
    count = 3 if case.resize else case.steps
    heat = (directory / 'compute.out').read_text().splitlines()
    exact(len(heat) == len(result) == count, 'Wrong number of state.xyz or compute.out frames')
    rows = thermo_rows(directory / 'thermo.out', count)
    for step, (frame, line, row) in enumerate(zip(result, heat, rows), 1):
        data = frame['data']
        check_identity(frame, initial, range(n), SCHEMA)
        check('charge', data['charge'], charge)
        check('time', header(frame, 'time', 1), [.5*step if case.steps > 1 else 0.], 1e-8)
        box = lattice(initial)
        if case.resize and step == 2:
            box[4*case.axis] += 8.
        check('lattice', lattice(frame), box, 1e-9)
        check('thermo lattice', row[9:], box, 1e-8)
        if case.steps == 1:
            pos = [x * box[4*(i % 3)] / case.lengths[i % 3]
                   for i, x in enumerate(initial['data']['pos'])]
            check('fixed positions', data['pos'], pos, 1e-9)
            check('fixed velocities', data['vel'], initial['data']['vel'], 1e-10)
        check_observables(frame, row, line, step)
    if case.steps > 1:
        energy = [(r[1]+r[2])/n for r in rows]
        check('NVE energy drift per atom', energy, [energy[0]]*count, 5e-4)
    if case.name == 'bond':
        data = result[0]['data']
        check('bond energy', data['potential'], [.125, .125], 1e-6)
        check('bond force', data['force'], [1, 0, 0, -1, 0, 0], 1e-6)
        check('bond virial', data['virial'], ([-5.] + [0.]*8)*2, 1e-6)
    return result


def compare(label, actual, reference):
    exact(len(actual) == len(reference) > 0, f'{label}: inconsistent frame count')
    charged = any(reference[0]['data']['charge'])
    limits = {'potential': (1e-4, 0.), 'force': (5e-4, 2e-5), 'virial': (2e-3, 2e-5),
              'heat': (2e-4, 2e-5)}
    if not charged:
        limits = {key: (2e-6, 2e-6) for key in limits}
    limits.update(pos=(1e-8, 0.), vel=(1e-9, 0.), charge=(0., 0.))
    maxima = {}
    for step, (a, b) in enumerate(zip(actual, reference), 1):
        for key, tol in limits.items():
            error = check(f'{label} frame {step} {key}', a['data'][key], b['data'][key], *tol)
            maxima[key] = max(maxima.get(key, 0.), error)
    print(label + ' ' + ' '.join(f'{k}={v:.3g}' for k, v in maxima.items()) + ' PASS', flush=True)


def run(args, case, label, binary, devices, logical=None, reject=False):
    directory = args.output / label
    write_inputs(directory, case, logical is not None or len(devices) > 1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices), OMP_NUM_THREADS='1')
    env.pop('HIP_VISIBLE_DEVICES', None)
    env.pop('GPUMD_ZHEYONG_PARTITIONS', None)
    if logical is not None:
        env['GPUMD_ZHEYONG_PARTITIONS'] = str(logical)
    log = directory / 'stdout.log'
    with log.open('w') as stream:
        process = subprocess.run([str(binary)], cwd=directory, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=args.timeout)
    output = log.read_text(errors='replace')
    if reject:
        p = logical or len(devices)
        message = f'Using {p} partitions along y requires at least 4 bins per partition.'
        exact(process.returncode != 0 and message in output,
              f'{label}: expected narrow-slab rejection for P={p}, see {log}')
        print(f'{label}: narrow-slab rejection PASS', flush=True)
        return
    try:
        exact(process.returncode == 0, f'exit {process.returncode}\n{output[-1200:]}')
        exact(re.findall(r'number of GPUs = (\d+)', output) == [str(len(devices))],
              'Unexpected device count')
        steps = [case.steps] * (3 if case.resize else 1)
        exact([int(x) for x in re.findall(r'^Run (\d+) steps\.', output, re.M)] == steps
              and output.count('Speed of this run =') == len(steps)
              and 'Finished running GPUMD.' in output, 'Incomplete run')
        exact('GPUFFT error:' not in output and 'CUDA Error:' not in output, 'GPU error')
        mesh = re.findall(r'PPPM mesh: (\d+) x (\d+) x (\d+)', output)
        exact(len(mesh) == int(case.name == 'pppm'), 'Unexpected PPPM selection')
        result = read_results(directory, case)
        return result, mesh
    except (OSError, ValueError, CheckError) as error:
        raise CheckError(f'{label}: {error} (see {directory})') from error


def layout(case, p, coordinates):
    # SlabGrid::boundary and the two bins of ordinary ghosts for depth one.
    width = buffered_cell_size(float(re.search(r'^cutoff (\S+)', case.ff, re.M)[1]) + 1.)
    length = case.lengths[case.axis]
    bins = int(length / width)
    cuts = [i * bins // p for i in range(p + 1)]
    cells = [int((x % length) / width) % bins for x in coordinates]
    owners = [((cell + 1) * p - 1) // bins for cell in cells]

    def extra(i, j):
        slab = owners[i]
        start, end = cuts[slab:slab+2]
        return (cells[j] - start + 2) % bins >= end - start + 4

    return owners, extra


def check_geometry(case, p):
    owners, extra = layout(case, p, [a[1][case.axis] for a in case.atoms])
    if case.name == 'migration':
        ok = owners == [0]*4
    elif case.name == 'bond':
        ok = owners == [0, 1] and extra(0, 1)
    elif case.name == 'chain_extra' or case.name.endswith('_only'):
        ok = owners == [0, 1, 1, 1] and extra(0, 3)
    elif case.name.startswith('chain_'):
        split = int(case.name.split('_')[1])
        ok = owners == [0]*split + [1]*(4-split)
    elif case.name.startswith('improper'):
        ok = owners == [0, p-1, 0, 0] and extra(0, 1) == (case.name == 'improper_extra')
    else:
        ok = owners[0] != owners[1] and owners[0] != owners[3]
    exact(ok, f'{case.name} P={p}: unexpected slab geometry {owners}')


def replay_migration(args, case, p, label, trajectory):
    # Predict the cached ownership from the actual trajectory. Only x changes.
    length = case.lengths[0]
    reference = [a[1][0] for a in case.atoms]
    owners, extra = layout(case, p, reference)
    samples = {}
    wrapped = False
    for step, frame in enumerate(trajectory, 1):
        xs = frame['data']['pos'][::3]
        wrapped |= xs[1] % length > length - 1.
        shift = max(abs(math.remainder(x - x0, length)) for x, x0 in zip(xs, reference))
        if shift >= .5:
            reference = xs
            owners, extra = layout(case, p, xs)
        elif shift > 0 and owners[0] != owners[2]:
            stage = 'extra-left' if extra(2, 0) else 'extra-right' if extra(0, 2) else 'ghost'
            samples.setdefault(stage, (step, frame))
    exact(wrapped and owners == [1, p-1, 1, p-1], f'{label}: incomplete migration {owners}')
    exact(list(samples) == ['extra-left', 'ghost', 'extra-right'],
          f'{label}: missing topology transitions, saw {list(samples)}')
    for stage, (step, frame) in samples.items():
        data = frame['data']
        atoms = [[symbol, list(data['pos'][3*i:3*i+3]), list(data['vel'][3*i:3*i+3]), mass]
                 for i, (symbol, _, _, mass) in enumerate(case.atoms)]
        snapshot = replace(case, atoms=atoms, steps=1)
        name = f'{label}-{stage}-step{step}'
        replay, _ = run(args, snapshot, name, args.single, args.devices[:1])
        compare(name, [frame], replay)


def correctness(args):
    device = args.devices[:1]
    for p in args.logical:
        targets = [('logical', args.emulated, device, p)]
        if len(args.devices) >= p:
            targets.append(('physical', args.single, args.devices[:p], None))
        # Molecular has no positive partition-count banner. Require the exact
        # diagnostic on the narrow axis before accepting any numerical results.
        for mode, binary, devices, logical in targets:
            run(args, replace(bond_case(p), axis=1), f'P{p}/narrow/{mode}',
                binary, devices, logical, reject=True)
        for case in suite(p, args.cases):
            check_geometry(case, p)
            root = f'P{p}/{case.name}'
            print(f'Running {root} along {"xyz"[case.axis]}', flush=True)
            base, mesh = run(args, case, root + '/baseline', args.baseline, device)
            single, grid = run(args, case, root + '/single', args.single, device)
            exact(grid == mesh, f'{root}: baseline and single PPPM mesh differ')
            compare(root + '/single vs baseline', single, base)
            for mode, binary, devices, logical in targets:
                label = root + '/' + mode
                actual, grid = run(args, case, label, binary, devices, logical)
                exact(grid == mesh, f'{label}: inconsistent PPPM mesh')
                compare(label + ' vs single', actual, single)
                if case.name == 'migration':
                    replay_migration(args, case, p, label, actual)
    print('Molecular targeted correctness: PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'single', 'emulated', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--devices', required=True, help='comma-separated GPU IDs, use 0 for emulation only')
    parser.add_argument('--logical', type=int, nargs='+', choices=(2, 3, 4), default=[2, 3, 4])
    parser.add_argument('--cases', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--timeout', type=float, default=900.)
    args = parser.parse_args()
    args.devices = [x.strip() for x in args.devices.split(',')]
    args.output = args.output.resolve()
    for key in ('baseline', 'single', 'emulated'):
        path = getattr(args, key).resolve()
        exact(path.is_file() and os.access(path, os.X_OK), f'Not executable: {path}')
        setattr(args, key, path)
    exact(all(x and not x.startswith('-') for x in args.devices)
          and len(set(args.devices)) == len(args.devices), 'Invalid physical devices')
    exact(len(set(args.logical)) == len(args.logical), 'Duplicate partition counts')
    exact(math.isfinite(args.timeout) and args.timeout > 0, 'Invalid timeout')
    print(f'Results: {args.output}', flush=True)
    correctness(args)


if __name__ == '__main__':
    try:
        main()
    except (CheckError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        print('ERROR:', error, file=sys.stderr, flush=True)
        sys.exit(1)
