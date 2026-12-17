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


"""Short qNEP trajectories and dispatch checks on two logical partitions."""

import math
import re

import cases
from checks import RESTART_SCHEMA, TOLERANCES, exact, frames, lattice, numbers
from qnep import LIMITS, SCHEMA, check, pppm_path


FIELD = (.13, -.09, .07)
AXIS = {1: 'x', 2: 'z', 3: 'x'}
STATE = {key: TOLERANCES[key] for key in ('pos', 'vel', 'unwrapped_position')}


def staged(mode, axis=None):
    return f'qNEP{mode}: path=staged P=2 devices=logical axis={axis or AXIS[mode]} kspace=ewald split=k'


def check_log(log, build, spec):
    exact(re.findall(r'number of GPUs = (\d+)', log) == ['1'], 'Expected one visible GPU')
    d3_count = len(spec['potentials']) if spec.get('d3') else 0
    exact(log.count('Add DFT-D3:') == d3_count, 'Unexpected DFT-D3 initialization count')
    steps = re.findall(r'^Run (\d+) steps\.', log, re.M)
    exact(steps == list(map(str, spec['steps'])), f'Unexpected run lengths {steps}')
    paths = re.findall(r'^qNEP\d+: path=.*', log, re.M)
    expected = spec['qnep_md'] if build == 'zheyong' else []
    exact(paths == [p for p in expected if p], f'Expected {expected}, got {paths}')
    if len(steps) > 1 and expected:
        segments = re.split(r'^Run \d+ steps\.', log, flags=re.M)[1:]
        per_run = [[path] if path else [] for path in expected]
        per_run.extend([] for _ in range(len(steps) - len(expected)))
        for i, segment in enumerate(segments):
            observed = re.findall(r'^qNEP\d+: path=.*', segment, re.M)
            exact(observed == per_run[i], f'Unexpected path in run {i+1}: {observed}')
    if spec['pppm']:
        models = len(spec['potentials'])
        exact(log.count('PPPM mesh:') == models, 'Expected one PPPM mesh report per model')
        estimates = re.findall(r'^PPPM force error estimate: (\S+) eV/A\.', log, re.M)
        exact(len(estimates) == models and all(math.isfinite(float(x)) for x in estimates),
              'Missing or invalid PPPM error estimate')


def evaluate(runner, label, build, model, potentials, modes, paths, *, steps=(1,),
             changes=(), moving=False, method='ewald', d3=False, bec=False, field=False, dpdt=False,
             axis=None, virial=True, late_kspace=False, partitions=2):
    files = {f'q{m}.txt': potentials[m] for m in modes}
    spec = dict(qnep_md=paths, steps=steps, partitions=partitions, d3=d3,
                potentials=files, pppm=method != 'ewald')
    text = ''
    for m in modes:
        selected = AXIS[m] if axis is None else axis
        direction = ' ' + selected if build == 'zheyong' and selected else ''
        text += f'potential q{m}.txt{direction}\n'
    if len(modes) > 1:
        text += 'potential_mode average\n'
    if d3:
        text += 'dftd3 pbe 3.1 3\n'
    if method and not late_kspace:
        text += f'kspace {method}\n'
    text += 'time_step 0.5\n' if moving else 'time_step 0\n'
    for i, count in enumerate(steps):
        if i == 1 and late_kspace:
            text += f'kspace {method}\n'
        if i and changes:
            text += f'change_box {changes[i-1]}\n'
        text += 'ensemble nve\n'
        if field and i == 1:
            text += f'add_efield 0 1 {FIELD[0]} {FIELD[1]} {FIELD[2]} bec\n'
        if dpdt:
            text += 'compute_dpdt 1\n'
        if moving:
            text += f'dump_restart {count}\n'
        tensor = ' virial' if virial else ''
        text += f'dump_xyz 1 s{i}.xyz precision double potential force{tensor} charge velocity'
        if moving:
            text += ' unwrapped_position'
        if bec and i == len(steps) - 1:
            text += ' bec'
        text += f'\nrun {count}\n'
    directory, _ = runner.execute(label, build, model, text, spec)
    initial = cases.only_frame(model)
    result = []
    for i, count in enumerate(steps):
        output = list(frames(directory / f's{i}.xyz'))
        exact(len(output) == count, f'{label} {build} run {i+1}: wrong frame count')
        schema = dict(SCHEMA, vel=('R', 3))
        if not virial:
            del schema['virial']
        if moving:
            schema['unwrapped_position'] = ('R', 3)
        if bec and i == len(steps) - 1:
            schema['bec'] = ('R', 9)
        for frame in output:
            data = frame['data']
            exact(frame['schema'] == schema, f'{label} {build}: unexpected XYZ fields')
            exact(frame['meta'].get('pbc') == initial['meta']['pbc'], f'{label} {build}: PBC')
            exact(data['species'] == initial['data']['species'], f'{label} {build}: atom order')
            check(label + ' mean charge', [math.fsum(data['charge']) / frame['n']], [0.], (1e-6, 0))
            if 'bec' in schema:
                exact(max(map(abs, data['bec'])) > 1e-6, 'Empty BEC output')
        result.extend(output)
    if moving:
        restart = directory / 'restart.xyz'
        saved = cases.only_frame(restart)
        exact(saved['schema'] == RESTART_SCHEMA, f'{label}: restart schema')
        for key in ('species', 'mass', 'group'):
            exact(saved['data'][key] == initial['data'][key], f'{label}: restart {key}')
        compare(label + ' restart', [saved], [result[-1]], fields={})
    if field:
        check_field(label, initial, result)
    if dpdt:
        check_dpdt(label, directory, result)
    return result


def compare(label, actual, reference, fields=LIMITS):
    exact(len(actual) == len(reference), label + ' frame count')
    errors = dict.fromkeys(fields, 0.)
    if fields and any('bec' in f['data'] for f in reference):
        errors['bec'] = 0.
    for i, (frame, ref) in enumerate(zip(actual, reference)):
        name = f'{label} frame {i} '
        check(name + 'box', lattice(frame), lattice(ref), TOLERANCES['box'])
        for key, tol in STATE.items():
            if key in frame['data']:
                check(name + key, frame['data'][key], ref['data'][key], tol)
        if 'bec' in errors and 'bec' in ref['data']:
            error = check(name + 'bec', frame['data']['bec'], ref['data']['bec'], (2e-5, 2e-5))
            errors['bec'] = max(errors['bec'], error)
        for key, tol in fields.items():
            error = check(name + key, frame['data'][key], ref['data'][key], tol)
            errors[key] = max(error, errors[key])
    if fields:
        print(label, *(f'{k}={e:.3g}' for k, e in errors.items()), 'PASS', flush=True)


def hydrogen_oxygen(path, periodic=True):
    """Atoms 0 and 2 cross x=0 and x=42 before the first half-skin displacement."""
    atoms = [('H', [.09, 8, 11], [-.32, 0, 0], 1.008),
             ('O', [2.2, 8.4, 11.1], [0, 0, 0], 15.999),
             ('H', [41.91, 12, 11], [.32, 0, 0], 1.008),
             ('O', [39.6, 12.1, 10.75], [0, 0, 0], 15.999),
             ('H', [16.4, 9, 10], [.42, 0, 0], 1.008),
             ('O', [23.6, 9.2, 10.1], [-.42, 0, 0], 15.999),
             ('O', [3.2, 10, 9], [0, 0, 0], 15.999),
             ('H', [38.3, 14, 12], [0, 0, 0], 1.008)]
    cases.write_state(path, dict(box=[[84, 0, 0], [0, 20, 0], [0, 0, 24]],
                                 pbc=(True, True, periodic), atoms=atoms))


def check_motion(model, trajectory):
    start = cases.only_frame(model)['data']['pos']
    first = trajectory[0]['data']
    x = first['unwrapped_position']
    end = trajectory[-1]['data']['unwrapped_position']
    exact(all(0 < v < 42 for v in start[::3]), 'Second partition must start empty')
    exact(x[0] < 0 and first['pos'][0] > 83 and x[6] > 42, 'Expected both crossings on step 1')

    def displacement(pos):
        return max(math.dist(pos[j:j+3], start[j:j+3]) for j in range(0, len(pos), 3))

    exact(displacement(x) < .5 < displacement(end), 'Did not straddle the half-skin threshold')
    exact(end[0] < 0 and end[6] > 42, 'Second partition did not stay occupied')
    exact(math.dist(start[12:15], start[15:18]) > 7 and math.dist(end[12:15], end[15:18]) < 6,
          'New pair did not enter the cutoff from outside the neighbor list')


def batio3(model, source, slab_height=None):
    """Place one cluster across the internal cuts and one across the periodic seams."""
    data = cases.only_frame(source)['data']
    masses = {'Ba': 137.327, 'Ti': 47.867, 'O': 15.999}
    atoms = []
    for offset in (24.9, -3.1):
        for i, symbol in enumerate(data['species']):
            x, y, z = data['pos'][3*i:3*i+3]
            pos = [(x + offset) % 60, y + 4, (z + offset) % 60]
            if slab_height is not None:
                pos = [pos[0] + .04 * pos[2], pos[2], y + 1]
            atoms.append((symbol, pos, [0, 0, 0], masses[symbol]))
    if slab_height is None:
        box = [[60, 0, 0], [0, 16, 0], [0, 0, 60]]
    else:
        box = [[60, 0, 0], [2.4, 60, 0], [0, 0, slab_height]]
    cases.write_state(model, dict(box=box, pbc=(True, True, slab_height is None), atoms=atoms))


def check_field(label, initial, result):
    before, after = (f['data'] for f in result)
    delta = [y - x for x, y in zip(before['force'], after['force'])]
    expected = []
    for i, group in enumerate(initial['data']['group']):
        for j in range(3):
            value = sum(FIELD[k] * after['bec'][9*i + 3*k + j] for k in range(3))
            expected.append(value if group == 1 else 0.)
    exact(max(map(abs, expected)) > 1e-3, 'Empty BEC field response')
    check(label + ' field force', delta, expected, LIMITS['force'])


def check_dpdt(label, directory, result):
    lines = (directory / 'dpdt.out').read_text().splitlines()
    rows = [numbers(s.split(), label) for s in lines if s.strip() and not s.startswith('#')]
    exact(len(rows) == len(result), label + ' dpdt sample count')
    integral = [0.] * 3
    for step, (row, frame) in enumerate(zip(rows, result), 1):
        bec, vel = frame['data']['bec'], frame['data']['vel']
        rate = [math.fsum(bec[9*i + 3*j + k] * vel[3*i + k]
                          for i in range(frame['n']) for k in range(3)) for j in range(3)]
        integral = [p + .5 * v for p, v in zip(integral, rate)]
        check(f'{label} dpdt step {step}', row, [.5 * step, *rate, *integral], (2e-6, 1e-5))
    exact(max(abs(x) for row in rows for x in row[1:4]) > 1e-5, 'Empty dpdt response')


def run_bec(runner, potentials, ho, bto):
    def pair(label, model, mode, method='ewald', **options):
        paths = [staged(mode)] if method == 'ewald' else [pppm_path(mode, 'z', 2, 10, '60x16x60')]

        def execute(build):
            return evaluate(runner, label, build, model, potentials, [mode], paths,
                            method=method, bec=True, **options)

        reference = execute('single')
        actual = execute('zheyong')
        if options.get('moving'):
            check_motion(model, actual)
        compare(label, actual, reference)

    pair('qNEP1-late-bec-field', bto, 1, steps=(1, 1), field=True)
    pair('qNEP2-bec', bto, 2)
    pair('qNEP3-bec-crossings-dpdt', ho, 3, steps=(8,), moving=True, dpdt=True)
    pair('qNEP2-bec-pppm', bto, 2, method='pppm')


def run_slab(runner, potentials, source):
    bto = runner.root / 'bto-slab.xyz'
    ho = runner.root / 'ho-slab.xyz'
    batio3(bto, source, slab_height=24)
    hydrogen_oxygen(ho, False)

    def pair(mode, model, axis, **options):
        label = f'qNEP{mode}-slab-{axis or "auto"}'
        paths = [staged(mode, axis)]
        ref = evaluate(runner, label, 'single', model, potentials, [mode], paths, **options)
        actual = evaluate(runner, label, 'zheyong', model, potentials, [mode], paths,
                          axis=axis, **options)
        data = ref[0]['data']
        z = data['pos'][2::3]
        mean_z = math.fsum(z) / len(z)
        moment = math.fsum(q * (h - mean_z) for q, h in zip(data['charge'], z))
        exact(abs(moment) > .01, label + ' needs a nonzero normal dipole')
        if options.get('moving'):
            check_motion(model, actual)
        compare(label, actual, ref)

    pair(1, bto, 'x', bec=True)
    pair(2, bto, 'y')
    pair(3, ho, '', steps=(8,), moving=True)

    def reject(label, model, axis, message):
        text = f'potential q1.txt {axis}\nkspace ewald\ntime_step 0\nensemble nve\nrun 1\n'
        spec = dict(partitions=2, potentials={'q1.txt': potentials[1]}, expected_error=message)
        runner.execute(label, 'zheyong', model, text, spec)
        print(label, 'PASS', flush=True)

    reject('slab-axis', bto, 'z', 'qNEP slab partition direction must be x or y.')
    narrow = runner.root / 'narrow.xyz'
    batio3(narrow, source, slab_height=11)
    reject('slab-vacuum', narrow, 'x', 'Slab vacuum gap must exceed the maximum cutoff.')


def run(runner, repo, suite='qnep-md'):
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    models = repo / 'tests/pytest/fixtures/models'
    potentials = {m: (models / f'qnep_mode{m}_BaTiO3.txt').read_text() for m in (1, 2)}
    potentials[3] = (fixtures / 'potentials/t10_qnep3.txt').read_text()
    source = fixtures / 'systems/pppm_batio3_8.xyz'
    if suite == 'qnep-slab':
        run_slab(runner, potentials, source)
        return
    ho, bto = runner.root / 'ho.xyz', runner.root / 'bto.xyz'
    hydrogen_oxygen(ho)
    batio3(bto, source)

    if suite == 'qnep-bec':
        run_bec(runner, potentials, ho, bto)
        return

    def pair(label, model, mode, paths, *, default_pppm=False, **options):
        def execute(build, method):
            return evaluate(runner, label, build, model, potentials, [mode], paths,
                            method=method, **options)
        ref = execute('single', 'pppm' if default_pppm else 'ewald')
        actual = execute('zheyong', None if default_pppm else 'ewald')
        if options.get('moving'):
            check_motion(model, actual)
        compare(label, actual, ref)
        return actual

    moving = pair('crossings', ho, 3, [staged(3)], steps=(8,), moving=True)
    restart = runner.root / 'crossings/zheyong/restart.xyz'
    changed = pair('restart-box', restart, 3, [staged(3)],
                   steps=(1, 1, 1), changes=('-26 -4 0', '26 4 0 .02 0 0'))
    compare('restart-state', changed[:1], moving[-1:])
    check('box lengths', [lattice(f)[0] for f in changed], [84, 58, 84], TOLERANCES['box'])
    check('box heights', [lattice(f)[4] for f in changed], [20, 16, 20], TOLERANCES['box'])
    check('box tilt', lattice(changed[-1])[5:8:2], [.32, .48], TOLERANCES['box'])

    refs = {m: evaluate(runner, f'ref{m}', 'single', bto, potentials, [m], [])[0] for m in (1, 2)}
    a, b = (refs[m]['data'] for m in (1, 2))
    exact(max(abs(x-y) for x, y in zip(a['charge'], b['charge'])) > 1e-4, 'Indistinct charges')
    mean = {k: [(x+y)*.5 for x, y in zip(a[k], b[k])] for k in ('potential', 'force', 'virial')}
    for order in ((1, 2), (2, 1)):
        label = f'average-{order[0]}{order[1]}'
        actual = evaluate(runner, label, 'zheyong', bto, potentials, order, list(map(staged, order)))
        # dump_xyz takes the charge from potential 0 in either order.
        ref = refs[order[0]]
        compare(label, actual, [dict(ref, data=dict(ref['data'], **mean))])

    pair('default-pppm', ho, 3, [pppm_path(3, 'x', 2, 10, '84x20x24')], default_pppm=True)
    run_slab(runner, potentials, source)
    d3 = pair('dftd3', bto, 1, [], d3=True)
    exact(any(abs(x-y) > 1e-6 for x, y in zip(d3[0]['data']['potential'], a['potential'])),
          'DFT-D3 did not change the energy')
    run_bec(runner, potentials, ho, bto)
