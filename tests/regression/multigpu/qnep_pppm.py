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


"""PPPM integration checks using one physical GPU and logical atom partitions."""

import math

import cases
import qnep_md as md
from checks import TOLERANCES, exact, frames, lattice, numbers, thermo_rows
from qnep import LIMITS, SCHEMA, check, pppm_path, prepare


def path(mode, mesh=None, *, fields=10, axis=None, count=2):
    if mesh is None:
        mesh = '84x20x24' if mode == 3 else '60x16x60'
    return pppm_path(mode, axis or md.AXIS[mode], count, fields, mesh)


def resize_ho(source, target, lengths):
    frame = cases.only_frame(source)
    data = frame['data']
    scale = [a / b for a, b in zip(lengths, lattice(frame)[::4])]
    atoms = []
    for i, element in enumerate(data['species']):
        pos = [data['pos'][3*i+j] * scale[j] for j in range(3)]
        atoms.append((element, pos, list(data['vel'][3*i:3*i+3]), data['mass'][i]))
    box = [[a if i == j else 0 for j in range(3)] for i, a in enumerate(lengths)]
    cases.write_state(target, dict(box=box, pbc=(True, True, True), atoms=atoms))


def check_plans(pair, root, ho):
    model = root / 'resize.xyz'
    resize_ho(ho, model, (83, 19.5, 23.5))
    changes = ('.1 0 0 0 0 .02', '3.9 0 0', '-29 0 0', '26 0 0',
               '9 0 0', '-35 0 0', '26 0 0')
    for fields in (4, 10):
        def staged(x):
            return path(3, f'{x}x20x24', fields=fields)

        expected = [staged(84), None, staged(90), None, None, staged(96), None, None]
        result = pair(f'plans-{fields}', model, 3, expected, axis='', virial=fields == 10,
                      changes=changes, steps=(1,) * len(expected))
        h = [lattice(f) for f in result]
        check('diagonal xx', [v[0] for v in h], [83, 83.1, 87, 58, 84, 93, 58, 84], (1e-8, 0))
        check('diagonal yy', [v[4] for v in h], [19.5] * len(expected), (1e-8, 0))
        check('tilt', [h[1][1], h[1][3]], [1.66, .39], (1e-8, 0))


def tilted_y(source, target):
    data = cases.only_frame(source)['data']
    atoms = []
    mass = {'Ba': 137.327, 'Ti': 47.867, 'O': 15.999}
    for center in (0, 32, 64):
        for i, element in enumerate(data['species']):
            x, y, z = data['pos'][3*i:3*i+3]
            y = (y + center - 3.1) % 97
            pos = [x + 4 + 2.4 * y / 97, y, z + 6]
            atoms.append((element, pos, [0, 0, 0], mass[element]))
    cases.write_state(target, dict(box=[[19.5, 0, 0], [2.4, 97, 0], [0, 0, 27.8]],
                                   pbc=(True, True, True), atoms=atoms))


def check_md(runner, repo):
    model = runner.root / 'dense.xyz'
    potential = prepare(repo, model, 2)
    initial = cases.only_frame(model)
    n = initial['n']
    for label, ensemble, fields, tensor, extra in (
            ('dense-nve', 'nve', 10, ' virial', ''),
            ('dense-npt', 'npt_ber 300 300 100 2 100 1000', 4, '', ''),
            ('heat-current', 'nvt_ber 300 300 100', 10, '', 'compute_hac 1 2 1\n')):
        spec = dict(qnep_md=[path(2, '18x18x128', fields=fields)], partitions=2,
                    steps=(3,), potentials={'potential.txt': potential}, pppm=True)

        def execute(build):
            direction = ' z' if build == 'zheyong' else ''
            text = (f'potential potential.txt{direction}\nkspace pppm 0.95\n'
                    f'velocity 300 seed 20261210\ntime_step 0.0001\nensemble {ensemble}\n'
                    f'{extra}dump_thermo 1\ndump_xyz 1 state.xyz precision double '
                    f'potential force{tensor} charge velocity\nrun 3\n')
            directory, _ = runner.execute(label, build, model, text, spec)
            rows = thermo_rows(directory / 'thermo.out', 3)
            output = list(frames(directory / 'state.xyz'))
            exact(len(output) == 3, label + ' frame count')
            schema = dict(SCHEMA, vel=('R', 3))
            if not tensor:
                del schema['virial']
            for row, frame in zip(rows, output):
                data = frame['data']
                exact(frame['schema'] == schema and data['species'] == initial['data']['species'],
                      label + ' output schema or atom ordering')
                check(label + ' mean charge', [math.fsum(data['charge']) / n], [0.], (1e-6, 0))
                check(label + ' mean force', [math.fsum(data['force'][j::3]) / n for j in range(3)],
                      [0.] * 3, (5e-5, 0))
                check(label + ' energy', [math.fsum(data['potential']) / n], [row[2] / n], (1e-8, 0))
            if label == 'dense-npt':
                exact(abs(lattice(output[-1])[8] - lattice(initial)[8]) > 1e-8, 'NPT box unchanged')
            else:
                exact(output[-1]['data']['pos'] != initial['data']['pos'], label + ' no motion')
            hac = []
            if extra:
                hac = [numbers(line.split(), 'HAC') for line in
                       (directory / 'hac.out').read_text().splitlines()
                       if line.strip() and not line.startswith('#')]
                exact(len(hac) == 2 and all(len(r) == 11 for r in hac), 'Invalid HAC output')
                exact(any(abs(v) > 0 for v in hac[0][1:6]), 'Empty heat current')
            return output, rows, hac

        ref, baseline, old_hac = execute('single')
        result, rows, hac = execute('zheyong')
        for row, old in zip(hac, old_hac):
            check(label + ' HAC time', row[:1], old[:1], (1e-12, 0))
            for j in (1, 6):
                scale = max(abs(v) for v in old[j:j+5])
                check(label + ' HAC', row[j:j+5], old[j:j+5], (1e-4 * scale, 2e-4))
        for row, old in zip(rows, baseline):
            check(label + ' T', row[:1], old[:1], TOLERANCES['temperature'])
            check(label + ' E', [x / n for x in row[1:3]], [x / n for x in old[1:3]],
                  TOLERANCES['potential'])
            check(label + ' P', row[3:9], old[3:9], TOLERANCES['pressure'])
            check(label + ' box', row[9:], old[9:], TOLERANCES['box'])
        md.compare(label, result, ref, fields=observables(tensor))


def observables(virial):
    return {key: tol for key, tol in LIMITS.items() if virial or key != 'virial'}


def run(runner, repo):
    root = runner.root
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    source = fixtures / 'systems/pppm_batio3_8.xyz'
    models = repo / 'tests/pytest/fixtures/models'
    potentials = {m: (models / f'qnep_mode{m}_BaTiO3.txt').read_text() for m in (1, 2)}
    potentials[3] = (fixtures / 'potentials/t10_qnep3.txt').read_text()

    def pair(label, model, mode, paths, *, method='pppm', **options):
        def execute(build):
            return md.evaluate(runner, label, build, model, potentials, [mode], paths,
                               method=method, **options)

        ref = execute('single')
        actual = execute('zheyong')
        md.compare(label, actual, ref, fields=observables(options.get('virial', True)))
        return actual

    bto, ho = root / 'bto.xyz', root / 'ho.xyz'
    md.batio3(bto, source)
    md.hydrogen_oxygen(ho)
    tilted = root / 'tilted.xyz'
    tilted_y(source, tilted)
    pair('tilted-y', tilted, 2, [path(2, '20x98x28', count=3, axis='y')], axis='y', partitions=3)
    check_plans(pair, root, ho)
    axes = root / 'axes.xyz'
    resize_ho(ho, axes, (63, 59, 24))
    pair('fixed-auto', axes, 3, [path(3, '64x60x24'), path(3, '64x72x24')],
         axis='', steps=(1, 1), changes=('0 12 0',))
    pair('fixed-y', axes, 3, [path(3, '64x60x24', axis='y')], axis='y')
    motion = pair('crossings', ho, 3, [path(3)], steps=(8,), moving=True, bec=True, dpdt=True)
    md.check_motion(ho, motion)
    restart = root / 'crossings/zheyong/restart.xyz'
    state = pair('restart-state', restart, 3, [path(3)], bec=True)
    md.compare('restart-boundary', state, motion[-1:])
    continued = pair('restart-continue', restart, 3, [path(3)], moving=True, steps=(2,))
    uninterrupted = md.evaluate(runner, 'continuous', 'single', ho, potentials, [3], [],
                                method='pppm', moving=True, steps=(10,))
    # A new process starts its image counters from zero.
    for frame in continued:
        del frame['data']['unwrapped_position']
    md.compare('restart-vs-continuous', continued, uninterrupted[-2:])

    pair('late-bec-field', bto, 1, [path(1)], steps=(1, 1), bec=True, field=True)
    pair('bec-four', bto, 2, [path(2, fields=4)], bec=True, virial=False)
    pair('late-kspace', ho, 3, [path(3, '108x28x30')], steps=(1, 1),
         method='pppm 0.8', late_kspace=True)
    slab, thin = root / 'slab.xyz', root / 'ho-slab.xyz'
    md.batio3(slab, source, slab_height=24)
    md.hydrogen_oxygen(thin, periodic=False)
    for mode, axis in ((1, 'x'), (2, 'y'), (3, '')):
        model = thin if mode == 3 else slab
        mesh = '84x20x24' if mode == 3 else '60x64x24'
        label = f'slab-{mode}-{axis or "auto"}'
        result = pair(label, model, mode, [path(mode, mesh, axis=axis)], axis=axis, bec=mode == 1)
        data = result[0]['data']
        z = data['pos'][2::3]
        mean_z = math.fsum(z) / len(z)
        exact(abs(math.fsum(q*(h-mean_z) for q, h in zip(data['charge'], z))) > .01,
              'Slab requires a nonzero normal dipole')

    refs = {m: md.evaluate(runner, f'pppm-ref{m}', 'single', bto, potentials, [m], [],
                           method='pppm')[0] for m in (1, 2)}
    a, b = [refs[m]['data'] for m in (1, 2)]
    exact(max(abs(x-y) for x, y in zip(a['charge'], b['charge'])) > 1e-4, 'Indistinct charges')
    mean = {k: [(x+y)*.5 for x, y in zip(a[k], b[k])] for k in ('potential', 'force', 'virial')}
    for order in ((1, 2), (2, 1)):
        label = f'average-{order[0]}{order[1]}'
        actual = md.evaluate(runner, label, 'zheyong', bto, potentials, order,
                             [path(m) for m in order], method='pppm')
        ref = refs[order[0]]
        md.compare(label, actual, [dict(ref, data=dict(ref['data'], **mean))])

    d3 = pair('dftd3', bto, 1, [], d3=True)
    exact(any(abs(x-y) > 1e-6 for x, y in zip(d3[0]['data']['potential'], a['potential'])),
          'DFT-D3 did not change energy')
    narrow = root / 'narrow.xyz'
    resize_ho(ho, narrow, (50, 20, 24))
    vacuum = root / 'vacuum.xyz'
    md.batio3(vacuum, source, slab_height=11)
    for label, model, mode, axis, message in (
            ('slab-z', slab, 1, 'z', 'qNEP slab partition direction must be x or y.'),
            ('vacuum', vacuum, 1, 'x', 'Slab vacuum gap must exceed the maximum cutoff.'),
            ('auto-too-narrow', narrow, 3, '', 'at least 8 bins per partition'),
            ('explicit-too-narrow', narrow, 3, 'x', 'at least 8 bins per partition')):
        text = f'potential q.txt {axis}\nkspace pppm\ntime_step 0\nensemble nve\nrun 1\n'
        spec = dict(partitions=2, potentials={'q.txt': potentials[mode]}, expected_error=message)
        runner.execute(label, 'zheyong', model, text, spec)
        print(label, 'expected rejection PASS', flush=True)
    for label, change, error in (
            ('fixed-too-narrow', '-8 12 0', 'at least 8 bins per partition'),
            ('small-box', '0 0 -11', 'Small boxes require a single partition.')):
        text = ('potential q.txt\nkspace pppm\ntime_step 0\nensemble nve\nrun 1\n'
                f'change_box {change}\nensemble nve\nrun 1\n')
        spec = dict(partitions=2, potentials={'q.txt': potentials[3]}, expected_error=error)
        runner.execute(label, 'zheyong', axes, text, spec)
    check_md(runner, repo)
    print('qNEP PPPM integration: PASS (including plan changes and input checks)')
