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


"""NEP-vdW and qNEP3-vdW with logical partitions on a single GPU."""

import math
import re

import cases
import qnep_md as md
from checks import exact, frames, lattice
from qnep import LIMITS, SCHEMA, check
from qnep_pppm import resize_ho


def check_log(log, build, spec):
    exact(re.findall(r'number of GPUs = (\d+)', log) == ['1'], 'Expected one visible GPU')
    exact(re.findall(r'^Run (\d+) steps\.', log, re.M) == list(map(str, spec['steps'])),
          'Unexpected run lengths')
    exact(f"Use the {spec['vdw']} potential" in log, 'Wrong vdW model')
    paths = re.findall(r'^(?:qNEP3|NEP)-vdW: path=.*', log, re.M)
    expected = spec['paths'] if build == 'zheyong' else []
    exact(paths == expected, f'Expected {expected}, got {paths}')
    if spec['pppm']:
        mesh = 'charge-vdW' if spec['vdw'] == 'qnep3_vdw' else 'vdW'
        exact(log.count(f'PPPM {mesh} mesh:') == 1, 'Expected one mesh report')


def bulk(source, target, axis):
    frame = cases.only_frame(source)
    lengths = list(lattice(frame)[::4])
    lengths[0] *= 6
    order = [(j - axis) % 3 for j in range(3)]
    box = [[lengths[i] if i == j else 0 for j in order] for i in order]
    if axis == 1:
        box[1][0] = 2.4
    atoms = []
    for cell in range(6):
        for i, element in enumerate(frame['data']['species']):
            r = list(frame['data']['pos'][3*i:3*i+3])
            r[0] = (r[0] + cell * lengths[0] / 6 - 1.1) % lengths[0]
            if axis == 1:
                r[2] += 2.4 * r[0] / lengths[0]
            atoms.append((element, [r[j] for j in order], [0, 0, 0],
                          1.008 if element == 'H' else 15.999))
    cases.write_state(target, dict(box=box, pbc=(True, True, True), atoms=atoms))


def run(runner, repo):
    root = runner.root
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    models = {}
    for axis, key in enumerate('xyz'):
        models[key] = root / f'{key}.xyz'
        bulk(fixtures / 'systems/t10_long_range_ttt.xyz', models[key], axis)
    moving, slab, resized = (root / f'{name}.xyz' for name in ('motion', 'slab', 'resize'))
    md.hydrogen_oxygen(moving)
    md.hydrogen_oxygen(slab, periodic=False)
    resize_ho(moving, resized, (83, 19.5, 23.5))

    def pair(name, model, charged, axis, p, mesh, *, fields=10, bec=False, changes=(), steps=1):
        key = 'qnep3_vdw' if charged else 'nep_vdw'
        tag = 'qNEP3-vdW' if charged else 'NEP-vdW'
        source = (fixtures / f'potentials/t10_{key}.txt').read_text()
        if axis == 'y':
            cutoff = 'cutoff 6 4 128 128'
            exact(source.count(cutoff) == 1, 'Expected two-element vdW fixture')
            source = source.replace(cutoff, 'cutoff 5 3.5 6 4 128 128\nzbl 1 3.5')
        staged = f'{tag}: path=staged P={p} devices=logical axis={axis or "x"} kspace='
        initial = cases.only_frame(model)
        motion = model == moving
        if mesh:
            def path(size):
                return staged + f'pppm fields={fields} mesh={size}'
            paths = [path(mesh)]
            if changes:
                paths.extend([path('90x20x24'), path('90x96x24')])
        else:
            paths = [staged + 'ewald split=k']
        spec = dict(vdw=key, steps=[steps] * (1 + len(changes)), partitions=p, paths=paths if p > 1 else [],
                    potentials={'potential.txt': source}, pppm=bool(mesh))
        schema = dict(SCHEMA, vel=('R', 3))
        if not charged:
            del schema['charge']
        if fields == 4:
            del schema['virial']
        if bec:
            schema['bec'] = ('R', 9)
        if motion:
            schema['unwrapped_position'] = ('R', 3)

        def evaluate(build):
            direction = ' ' + axis if axis and build == 'zheyong' else ''
            text = f'potential potential.txt{direction}\n'
            if not mesh:
                text += 'kspace ewald\n'
            text += 'time_step 0.5\n' if motion else 'time_step 0\n'
            for i, count in enumerate(spec['steps']):
                if i:
                    text += f'change_box {changes[i-1]}\n'
                text += f'ensemble nve\ndump_xyz 1 s{i}.xyz precision double potential force velocity'
                for field in ('virial', 'charge', 'bec', 'unwrapped_position'):
                    if field in schema:
                        text += ' ' + field
                text += f'\nrun {count}\n'
            folder, _ = runner.execute(name, build, model, text, spec)
            result = []
            for i, count in enumerate(spec['steps']):
                output = list(frames(folder / f's{i}.xyz'))
                exact(len(output) == count, name + ' frame count')
                for frame in output:
                    data = frame['data']
                    exact(frame['schema'] == schema and data['species'] == initial['data']['species']
                          and frame['meta']['pbc'] == initial['meta']['pbc'], name + ' XYZ format')
                    if charged:
                        check(name + ' mean charge', [math.fsum(data['charge']) / frame['n']],
                              [0.], (1e-6, 0))
                    if bec:
                        exact(max(map(abs, data['bec'])) > 1e-6, name + ' empty BEC')
                result.extend(output)
            return result

        ref = evaluate('single')
        result = evaluate('zheyong')
        md.compare(name, result, ref, fields={k: v for k, v in LIMITS.items() if k in schema})
        if motion:
            md.check_motion(model, result)
        if changes:
            check(name + ' lengths', [lattice(f)[0] for f in result], [83, 83.1, 87, 58, 84, 84],
                  (1e-8, 0))

    pair('vdw-single', models['x'], False, '', 1, '120x24x30', fields=4)
    pair('qvdw-single', models['x'], True, '', 1, '120x24x30', bec=True)
    pair('vdw-x-4', models['x'], False, 'x', 2, '120x24x30', fields=4)
    pair('vdw-y-10-zbl', models['y'], False, 'y', 3, '30x120x24')
    pair('qvdw-z-4', models['z'], True, 'z', 4, '24x30x120', fields=4)
    pair('qvdw-x-10-bec', models['x'], True, 'x', 2, '120x24x30', bec=True)
    pair('vdw-ewald', models['x'], False, 'x', 2, None)
    pair('vdw-ewald-y-zbl', models['y'], False, 'y', 3, None)
    pair('qvdw-ewald-z', models['z'], True, 'z', 4, None, bec=True)
    pair('qvdw-ewald-slab', slab, True, 'x', 2, None, bec=True)
    pair('qvdw-ewald-motion', moving, True, 'x', 2, None, bec=True, steps=8)
    pair('qvdw-ewald-resize', resized, True, '', 2, None,
         changes=('.1 0 0 0 0 .02', '3.9 0 0', '-29 0 0', '26 0 0', '0 75 0'))
    pair('qvdw-pppm-slab', slab, True, '', 2, '84x20x24', bec=True)
    pair('qvdw-crossings', moving, True, 'x', 2, '84x20x24', bec=True, steps=8)
    pair('qvdw-resize', resized, True, '', 2, '84x20x24',
         changes=('.1 0 0 0 0 .02', '3.9 0 0', '-29 0 0', '26 0 0', '0 75 0'))
    runner.execute('vdw-slab-axis', 'zheyong', slab, 'potential v.txt z\ntime_step 0\nensemble nve\nrun 1\n',
                   dict(partitions=2, expected_error='qNEP slab partition direction must be x or y.',
                        potentials={'v.txt': (fixtures / 'potentials/t10_qnep3_vdw.txt').read_text()}))
    print('NEP-vdW and qNEP3-vdW: PASS (15 comparisons and slab-axis check).')
