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


"""Fixed-coordinate qNEP comparisons against an ordinary one-GPU build."""

import math
import re

from cases import only_frame
from checks import CheckError, TOLERANCES, exact, frames, lattice, metric, thermo_rows


SCHEMA = {'species': ('S', 1), 'pos': ('R', 3), 'charge': ('R', 1),
          'potential': ('R', 1), 'force': ('R', 3), 'virial': ('R', 9)}
LIMITS = {'charge': (5e-6, 0), 'potential': (1e-4, 0),
          'force': TOLERANCES['force'], 'virial': TOLERANCES['virial']}


def stationary_coordinate(value, side, inverse):
    """Match the Cartesian-fractional round trip in gpu_apply_pbc at zero time step."""
    for _ in range(16):
        projected = side * (inverse * value)
        if projected == value:
            return value
        value = projected
    raise CheckError('The qNEP fixture coordinate did not stabilize under periodic wrapping')


def prepare(repo, model, mode):
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    if mode == 3:
        source = 't10_long_range_ttt.xyz'
        potential = fixtures / 'potentials/t10_qnep3.txt'
        repeat = (6, 1, 1)
    else:
        source = 'pppm_batio3_8.xyz'
        potential = repo / f'tests/pytest/fixtures/models/qnep_mode{mode}_BaTiO3.txt'
        repeat = (2, 2, 15)
    cell = only_frame(fixtures / 'systems' / source)
    data = cell['data']
    length = lattice(cell)[::4]
    x, y, z = [a * k for a, k in zip(length, repeat)]
    if mode == 3:
        volume = x * (y * z)
        inverse = (y * z / volume, x * z / volume, x * y / volume)
    n = cell['n'] * math.prod(repeat)
    exact(n == (144 if mode == 3 else 2400), 'Unexpected qNEP fixture size')
    with model.open('w', encoding='utf-8') as out:
        out.write(f'{n}\nLattice="{x} 0 0 0 {y} 0 0 0 {z}" pbc="T T T" ')
        out.write('Properties=species:S:1:pos:R:3:group:I:1\n')
        for iz in range(repeat[2]):
            for iy in range(repeat[1]):
                for ix in range(repeat[0]):
                    for i, element in enumerate(data['species']):
                        pos = [data['pos'][3*i+d] + k*length[d]
                               for d, k in enumerate((ix, iy, iz))]
                        if mode == 3:
                            pos[0] += -.15 + (.13 if ix == i == 0 else 0.)
                            pos = [stationary_coordinate(v % side, side, inv)
                                   for v, side, inv in zip(pos, (x, y, z), inverse)]
                        elif (ix, iy, iz, i) == (0, 0, 7, 1):
                            pos[2] += .61
                        xyz = ' '.join(format(v % size, '.17g') for v, size in zip(pos, (x, y, z)))
                        out.write(f'{element} {xyz} 0\n')
    return potential.read_text(encoding='utf-8')


def pppm_path(mode, axis, count, fields, mesh):
    return (f'qNEP{mode}: path=staged P={count} devices=logical axis={axis} '
            f'kspace=pppm fields={fields} mesh={mesh}')


def check_log(log, build, spec):
    mode, axis = spec['qnep']
    count = spec['partitions']
    exact(re.findall(r'number of GPUs = (\d+)', log) == ['1'], 'Expected one visible GPU')
    exact(f'Use the NEP4-Charge{mode} potential' in log, 'Wrong charge model')
    exact(re.findall(r'^Run (\d+) steps\.', log, re.M) == ['2'], 'Expected a two-step run')
    paths = re.findall(r'^qNEP\d+: path=.*', log, re.M)
    if 'fields' in spec:
        mesh = spec['mesh']
        reported = re.findall(r'^PPPM mesh: (\d+) x (\d+) x (\d+) ', log, re.M)
        exact(['x'.join(k) for k in reported] == [mesh], f'Expected mesh {mesh}, got {reported}')
        estimates = re.findall(r'^PPPM force error estimate: (\S+) eV/A\.', log, re.M)
        exact(len(estimates) == 1 and math.isfinite(float(estimates[0])), 'Invalid PPPM estimate')
        expected = pppm_path(mode, axis, count, spec['fields'], mesh)
    else:
        expected = f'qNEP{mode}: path=staged P={count} devices=logical axis={axis} kspace=ewald split=k'
    if build == 'zheyong':
        exact(paths == [expected], f'Expected {expected}, got {paths}')
    else:
        exact(not paths, f'Unexpected reference path {paths}')


def check(label, actual, reference, limits):
    result = metric(actual, reference, *limits)
    if result['exceedances']:
        index = max(range(len(actual)), key=lambda i: abs(actual[i] - reference[i]))
        key = label.split()[-1]
        width = 9 if key == 'bec' else SCHEMA.get(key, ('R', 1))[1]
        first = result['first_mismatches'][0]['index']
        raise CheckError(f'{label} max_abs={result["max_abs"]:.6g} RMS={result["rms"]:.6g} '
                         f'outside={result["exceedances"]}/{len(actual)} first={first} '
                         f'worst index={index} (row={index//width}, component={index%width}), '
                         f'got {actual[index]:.12g}, expected {reference[index]:.12g}')
    return result['max_abs']


def read_results(directory, initial, fields=None):
    schema = dict(SCHEMA)
    if fields == 4:
        del schema['virial']
    rows = thermo_rows(directory / 'thermo.out', 2)
    snapshots = list(frames(directory / 'state.xyz'))
    exact(len(snapshots) == 2, 'Expected two qNEP snapshots')
    n = initial['n']
    for frame, row in zip(snapshots, rows):
        data = frame['data']
        exact(frame['schema'] == schema and frame['n'] == n, 'Invalid qNEP XYZ output')
        exact(data['species'] == initial['data']['species'], 'Atom identity or order changed')
        check('lattice', lattice(frame), lattice(initial), (1e-10, 0))
        check('coordinates', data['pos'], initial['data']['pos'], (1e-9, 0))
        check('sum of atomic energies', [math.fsum(data['potential']) / n], [row[2] / n], (1e-8, 0))
        check('mean charge', [math.fsum(data['charge']) / n], [0.], (1e-6, 0))
        check('mean force', [math.fsum(data['force'][j::3]) / n for j in range(3)],
              [0.] * 3, (5e-5, 0))
    data = [frame['data'] for frame in snapshots]
    for key, tol in LIMITS.items():
        if key in schema:
            check('repeat ' + key, data[1][key], data[0][key], tol if fields else (1e-10, 0))
    return data, rows


def compare(candidate, reference, n, cross_fields=False):
    data, rows = candidate
    original, old_rows = reference
    keys = ('charge', 'force') if cross_fields else [key for key in LIMITS if key in data[0]]
    errors = {key: max(check(f'frame {i} {key}', frame[key], original[i][key], LIMITS[key])
                       for i, frame in enumerate(data)) for key in keys}
    for row, old in zip(rows, old_rows):
        for d in range(18):
            key = 'temperature' if d == 0 else 'potential' if d < 3 else 'pressure' if d < 9 else 'box'
            scale = n if d in (1, 2) else 1
            check(f'thermo column {d}', [row[d] / scale], [old[d] / scale], TOLERANCES[key])
    return ' '.join(f'{key}={value:.3g}' for key, value in errors.items())


def run(runner, repo, partitions, modes=(1, 2, 3)):
    for mode in modes:
        axis = 'x' if mode == 3 else 'z'
        model = runner.root / f'qnep{mode}.xyz'
        potential = prepare(repo, model, mode)
        initial = only_frame(model)
        reference = None
        for count in [1] + partitions:
            name = f'qNEP{mode} P={count}'
            build = 'single' if count == 1 else 'zheyong'
            direction = '' if count == 1 else ' ' + axis
            text = (f'potential potential.txt{direction}\nkspace ewald\n'
                    'velocity 300 seed 20261210\ntime_step 0\nensemble nve\ndump_thermo 1\n'
                    'dump_xyz 1 state.xyz precision double potential force virial charge\nrun 2\n')
            spec = {'qnep': (mode, axis), 'partitions': count, 'potentials': {'potential.txt': potential}}
            try:
                directory, _ = runner.execute(f'qnep{mode}-p{count}', build, model, text, spec)
                result = read_results(directory, initial)
                if count == 1:
                    reference = result
                else:
                    print(name, compare(result, reference, initial['n']), 'PASS', flush=True)
            except CheckError as error:
                raise CheckError(f'{name}: {error}') from error
    print(f'qNEP Ewald: PASS ({len(modes)*len(partitions)} comparisons, two output frames each).')


def run_pppm(runner, repo, partitions):
    cases = {1: ('z', 'kspace pppm 0.95\n', '18x18x128'),
             2: ('z', 'kspace pppm 0.96\n', '18x18x126'),
             3: ('x', '', '120x24x30')}
    for mode, (axis, method, mesh) in cases.items():
        model = runner.root / f'pppm{mode}.xyz'
        potential = prepare(repo, model, mode)
        initial = only_frame(model)
        four = {}
        for fields in (4, 10):
            virial = ' virial' if fields == 10 else ''
            for count in [1] + partitions:
                name = f'qNEP{mode} PPPM P={count} axis={axis} fields={fields} mesh={mesh}'
                build = 'single' if count == 1 else 'zheyong'
                direction = '' if count == 1 else ' ' + axis
                text = (f'potential potential.txt{direction}\n{method}'
                        'velocity 300 seed 20261210\ntime_step 0\nensemble nve\ndump_thermo 1\n'
                        f'dump_xyz 1 state.xyz precision double potential force{virial} charge\nrun 2\n')
                spec = dict(qnep=(mode, axis), partitions=count, fields=fields,
                            mesh=mesh, potentials={'potential.txt': potential})
                label = f'pppm{mode}-f{fields}-p{count}'
                try:
                    directory, _ = runner.execute(label, build, model, text, spec)
                    result = read_results(directory, initial, fields)
                    if fields == 4:
                        four[count] = result
                    else:
                        compare(result, four[count], initial['n'], cross_fields=True)
                    if count == 1:
                        reference = result
                    else:
                        print(name, compare(result, reference, initial['n']), 'PASS', flush=True)
                except CheckError as error:
                    raise CheckError(f'{name}: {error}') from error
    print(f'qNEP PPPM: PASS ({6*len(partitions)} comparisons, two output frames each).')
