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


import math

import cases
import checks
from checks import exact


def partition_case(runner, name, steps=10):
    exact(runner.partitions == 2, 'Expected two partitions for ' + name)
    thermal = name == 'nep_temperature'
    width = checks.BIN_WIDTH
    cut = 12 * width
    length = 24 * width + 1.e-6
    offsets = [.42, -1.38 if name == 'cross_zbl' else -3.2, -6.1, -10., 17., -17.]
    atoms = [('Cu', [cut + x, 7.1 + .13 * i, 7.5 + .12 * (i % 2)],
              [0., .002 * (-1)**i, 0.], 63 + i / 8)
             for i, x in enumerate(offsets)]
    boundary = {'grow_centers': cut - 2 * width, 'grow_local': cut - 4 * width}.get(name)
    if boundary:
        atoms[3][1][:2] = [boundary - .45, 18.]
        atoms[3][2][0] = .06 / cases.DT
    model = runner.root / (name + '.xyz')
    cases.write_state(model, {'box': [[length, 0, 0], [0, 24, 0], [0, 0, 24]],
                              'pbc': (True,) * 3, 'atoms': atoms})
    text, spec = cases.correctness(name, runner.partitions, steps)
    if thermal:
        spec['potentials'] = {'potential.txt': (
            'nep 1 Cu\nformat_version 1\nmodel nep_temperature\n'
            'cutoff 6 5 16 16\nn_max 0 0\nbasis_size 1 1\nl_max 2 0 0\n'
            'ann 1 0\nenergy_reference 0.25\n@ parameters 11\n'
            '0.5 0.4 0.3 1 0 1 0 0.7 0.2 0.6 0.3\n@ q_scaler 4\n1 1 1 0.001\n')}
    if name == 'cross_zbl':
        with runner.potential.open() as stream:
            exact([next(stream, '').split() for _ in range(4)][-1] == ['zbl', '1', '2'],
                  'Expected NEP89 ZBL radii of 1 and 2 Angstrom')
    ok, _ = runner.pair(name, model, text, spec)
    if not ok:
        return False

    before = (2, 4, 4 if name == 'grow_local' else 5)
    after = (2, 5 if name == 'grow_centers' else 4, 5)
    for build in ('single', 'zheyong'):
        frames = list(checks.frames(runner.root / name / build / 'state.xyz'))
        exact(len(frames) == 2, name + ' expected output at steps 5 and 10')
        for step, frame, expected in zip((5, 10), frames, (before, after)):
            pos = frame['data']['pos']
            if boundary:
                delta = pos[9] - atoms[3][1][0]
                exact(abs(delta - .06 * step) < checks.TOLERANCES['pos'][0],
                      name + ' isolated Cu displacement')
            counts = tuple(sum(cut - h <= x < length or x < h for x in pos[::3])
                           for h in (0, 2 * width, 4 * width))
            exact(counts == expected, f'{name} {build} partition 1 counts {counts} != {expected}')
            i, j, k = pos[:3], pos[3:6], pos[6:9]
            exact(k[0] < j[0] < cut < i[0] and math.dist(j, k) < 5
                  and math.dist(i, j) < (2 if name == 'cross_zbl' else 5)
                  and math.dist(i, k) > 6, name + ' boundary geometry changed')
            if thermal:
                pe = frame['data']['potential'][4]
                exact(abs(pe - (0.25 + math.tanh(.3))) < 1e-6,
                      build + ' isolated Cu temperature response failed')
    if before != after:
        print(f'  Partition 1 geometry (owned, centers, local) steps 5 -> 10: {before} -> {after}')
    return True


MODELS = {
    'A': ('x', '4 3 16 16', 2, '0.5 0.4 0.3 0.1 1 0 0.7 0.2 0.6 0.3'),
    'B': ('z', '6 5 24 20', 3, '0.6 -0.3 0.5 0.2 0.3 1.2 0.1 0.9 -0.2 0.5 0.2'),
}
POINTS = [(36.001, 8., 35.6), (34.4, 8.5, 36.3), (30.7, 9.1, 37.),
          (38.3, 8.4, 36.8), (1.1, 7., 8.), (70.6, 8., 8.4),
          (16., 9., 2.), (16., 9., 69.5)]
FIELDS = ('force', 'potential', 'virial')


def compare(actual, expected, field, label):
    result = checks.metric(actual, expected, *checks.TOLERANCES[field])
    exact(not result['exceedances'], f'{label} {field} mismatch {result}')


def read_output(path, steps):
    frames = list(checks.frames(path))
    exact(len(frames) == steps, f'{path}: wrong frame count')
    schema = {k: checks.SCHEMA[k] for k in ('species', 'pos', 'vel') + FIELDS}
    for frame in frames:
        exact(frame['schema'] == schema and frame['data']['species'] == ['Cu'] * len(POINTS),
              f'{path}: invalid output')
    return [frame['data'] for frame in frames]


def model_run(runner, build, keys, mode='', steps=1, partitions=None):
    if partitions is None:
        partitions = runner.partitions
    atoms = [('Cu', [x - 1, y, z - 1], [-.008 if i == 0 else .002, .002 * (-1)**i, 0.], 63 + i / 8)
             for i, (x, y, z) in enumerate(POINTS)]
    model = runner.root / 'models.xyz'
    cases.write_state(model, {'box': [[72, 0, 0], [0, 24, 0], [0, 0, 72]],
                              'pbc': (True,) * 3, 'atoms': atoms})
    potentials = {}
    text = ''
    for key in keys:
        axis, cutoff, lmax, params = MODELS[key]
        potentials[key + '.txt'] = (
            f'nep 1 Cu\nformat_version 1\nmodel nep\ncutoff {cutoff}\n'
            f'n_max 0 0\nbasis_size 1 1\nl_max {lmax} 0 0\nann 1 0\n'
            f'energy_reference 0\n@ parameters {len(params.split())}\n{params}\n'
            f'@ q_scaler {lmax + 1}\n' + '1 ' * (lmax + 1) + '\n')
        text += f'potential {key}.txt {axis}\n'
    if mode:
        text += f'potential_mode {mode}\n'
    text += f'time_step {cases.DT if steps > 1 else 0}\nensemble nve\n'
    text += f'dump_xyz 1 state.xyz precision double velocity force potential virial\nrun {steps}\n'
    label = f'models/P{partitions}/{keys}_{mode}_{steps}'
    spec = {'steps': [steps], 'potentials': potentials, 'partitions': partitions}
    directory, _ = runner.execute(label, build, model, text, spec)
    states = read_output(directory / 'state.xyz', steps)
    if steps == 1:
        original = cases.only_frame(model)['data']['pos']
        exact(not checks.metric(states[0]['pos'], original, 1e-12)['exceedances'],
              label + ' positions changed')
    return states


def models(runner, steps=3):
    exact(runner.partitions == 2, 'Expected two partitions for distinct Cu models')
    a, b = [model_run(runner, 'single', key)[0] for key in 'AB']
    for field in FIELDS:
        threshold = 10 * checks.TOLERANCES[field][0]
        exact(min(max(map(abs, v[field])) for v in (a, b)) > threshold and
              checks.metric(a[field], b[field], threshold)['exceedances'],
              'Weak or indistinguishable references for ' + field)
    exact(max(map(abs, a['force'][-6:])) < 1e-10 and max(map(abs, b['force'][-6:])) > 0.005,
          'Expected a pair seen only by B')
    for p, keys, mode in [(1, 'AB', 'sum'), (2, 'AB', 'sum'), (2, 'BA', 'sum'), (2, 'AB', 'average')]:
        data = model_run(runner, 'zheyong', keys, mode, partitions=p)
        denom = 2 if mode == 'average' else 1
        for field in FIELDS:
            expected = [(x + y) / denom for x, y in zip(a[field], b[field])]
            compare(data[0][field], expected, field, f'P={p} {keys} {mode}')

    single = model_run(runner, 'single', 'AB', 'sum', steps)
    partitioned = model_run(runner, 'zheyong', 'AB', 'sum', steps)
    exact(POINTS[0][0] - 1 > 35 > max(single[0]['pos'][0], partitioned[0]['pos'][0]),
          'A+B did not cross the partition boundary')
    for i, (state, ref) in enumerate(zip(partitioned, single)):
        for field in ('pos', 'vel') + FIELDS:
            compare(state[field], ref[field], field, f'moving sum step={i + 1}')
    return True
