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


"""Strict standard-library readers and independent MD output checks."""

from array import array
from itertools import zip_longest
import math
from pathlib import Path
import re


TOLERANCES = {
    'pos': (0.00002, 0),
    'unwrapped_position': (0.00002, 0),
    'vel': (0.00002, 0),
    'force': (0.0005, 0.00002),
    'potential': (0.00005, 0),
    'virial': (0.002, 0.00002),
    'box': (0.000001, 0),
    'temperature': (0.003, 0.00002),
    'pressure': (0.003, 0.00002),
    'energy_solid': (0.0005, 0),
    'energy_water': (0.002, 0),
}


class CheckError(Exception):
    pass


def numbers(values, label):
    try:
        result = [float(x) for x in values]
    except (TypeError, ValueError) as error:
        raise CheckError('{}: invalid numeric value ({})'.format(label, error))
    if not all(math.isfinite(x) for x in result):
        raise CheckError('{}: non-finite value'.format(label))
    return result


def metric(left, right, atol, rtol=0):
    if len(left) != len(right):
        raise CheckError('Array length differs: {} != {}'.format(len(left), len(right)))
    if not left:
        raise CheckError('Empty numeric comparison')
    maximum, scaled_squared, exceedances, first = 0.0, 0.0, 0, []
    for i, (a, b) in enumerate(zip(left, right)):
        if not math.isfinite(a) or not math.isfinite(b):
            raise CheckError('Non-finite numeric output at index {}'.format(i))
        error = abs(a - b)
        if not math.isfinite(error):
            raise CheckError('Numeric difference overflows at index {}'.format(i))
        if error > maximum:
            scaled_squared = 1.0 + scaled_squared * (maximum / error) ** 2
            maximum = error
        elif error:
            scaled_squared += (error / maximum) ** 2
        if error > atol + rtol * abs(b):
            exceedances += 1
            if len(first) < 4:
                first.append({'index': i, 'new': a, 'reference': b, 'abs_error': error})
    return {'values': len(left), 'max_abs': maximum, 'rms': maximum * math.sqrt(scaled_squared / len(left)),
            'exceedances': exceedances, 'atol': atol, 'rtol': rtol, 'first_mismatches': first}


def frames(path):
    aliases = {'forces': 'force', 'energy_atom': 'potential'}
    with Path(path).open(encoding='utf-8') as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            try:
                count = int(line.strip())
            except ValueError:
                raise CheckError('{}: malformed XYZ atom count'.format(path))
            if count <= 0:
                raise CheckError('{}: nonpositive XYZ atom count'.format(path))
            header = stream.readline()
            meta = {k.lower(): quoted if quoted else bare
                    for k, quoted, bare in re.findall(r'(\w+)=(?:"([^\"]*)"|([^\s]+))', header)}
            raw_schema = meta.get('properties', '').split(':')
            if not raw_schema or len(raw_schema) % 3:
                raise CheckError('{}: missing/malformed Properties'.format(path))
            schema, data, order = {}, {}, []
            for name, kind, width in zip(raw_schema[::3], raw_schema[1::3], raw_schema[2::3]):
                name = aliases.get(name, name)
                try:
                    width = int(width)
                except ValueError:
                    raise CheckError('{}: invalid XYZ property width for {}'.format(path, name))
                if name in schema or kind not in ('S', 'R', 'I') or width < 1:
                    raise CheckError('{}: invalid XYZ schema'.format(path))
                schema[name] = (kind, width)
                data[name] = [] if kind == 'S' else array('d')
                order.append(name)
            columns = sum(width for _, width in schema.values())
            for atom in range(count):
                fields = stream.readline().split()
                if len(fields) != columns:
                    raise CheckError('{}: incomplete/wrong-width atom row {}'.format(path, atom))
                offset = 0
                for name in order:
                    kind, width = schema[name]
                    values = fields[offset:offset + width]
                    if kind == 'S':
                        data[name].extend(values)
                    else:
                        parsed = numbers(values, '{} atom {} {}'.format(path, atom, name))
                        if kind == 'I' and any(x != int(x) for x in parsed):
                            raise CheckError('{}: noninteger {}'.format(path, name))
                        data[name].extend(parsed)
                    offset += width
            yield {'n': count, 'schema': schema, 'data': data, 'meta': meta}


def thermo_rows(path, expected=None):
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            stripped = line.strip()
            # GPUMD writes a comment header at the start of each run segment.
            if not stripped or stripped.startswith('#'):
                continue
            row = numbers(line.split(), str(path))
            if len(row) != 18:
                raise CheckError('{}: expected 18 thermo columns, got {}'.format(path, len(row)))
            rows.append(row)
    if not rows or (expected is not None and len(rows) != expected):
        raise CheckError('{}: expected {} thermo rows, got {}'.format(path, expected, len(rows)))
    return rows


SCHEMA = {'species': ('S', 1), 'pos': ('R', 3), 'mass': ('R', 1),
          'vel': ('R', 3), 'force': ('R', 3), 'potential': ('R', 1),
          'virial': ('R', 9), 'group': ('I', 1), 'unwrapped_position': ('R', 3)}
RESTART_SCHEMA = {k: SCHEMA[k] for k in ('species', 'pos', 'mass', 'vel', 'group')}


def exact(condition, label):
    if not condition:
        raise CheckError(label)


def lattice(frame):
    box = numbers(frame['meta'].get('lattice', '').split(), 'XYZ lattice')
    exact(len(box) == 9, 'XYZ lattice must have nine entries')
    volume = (box[0] * (box[4] * box[8] - box[5] * box[7]) -
              box[1] * (box[3] * box[8] - box[5] * box[6]) +
              box[2] * (box[3] * box[7] - box[4] * box[6]))
    exact(math.isfinite(volume) and volume > 0, 'Nonpositive XYZ cell volume')
    return box


def select(values, indices, width):
    return [values[i * width + j] for i in indices for j in range(width)]


def check_identity(frame, initial, indices, schema):
    exact(frame['n'] == len(indices) and frame['schema'] == schema,
          'Unexpected XYZ atom count or property schema')
    lattice(frame)
    exact(frame['meta'].get('pbc') == initial['meta'].get('pbc'), 'PBC changed')
    for key in ('species', 'mass', 'group'):
        expected = select(initial['data'][key], indices, schema[key][1])
        exact(list(frame['data'][key]) == expected, key + ': atom identity/order changed')


def header(frame, key, width):
    values = numbers(frame['meta'].get(key, '').split(), 'XYZ header ' + key)
    exact(len(values) == width, 'Invalid XYZ header ' + key)
    return values


def check_trajectory(path, schema, restart_schema):
    initial, = frames(path / 'model.xyz')
    n = initial['n']
    states = list(frames(path / 'state.xyz'))
    rows = thermo_rows(path / 'thermo.out', len(states))
    for frame, row in zip(states, rows):
        check_identity(frame, initial, range(n), schema)
        total = math.fsum(frame['data']['potential'])
        exact(abs(total - row[2]) < n * 1e-8, f'{path}: wrong thermo potential energy')
        exact(abs(total - header(frame, 'energy', 1)[0]) < n * 1e-8, f'{path}: wrong XYZ energy')
        if 'virial' in schema:
            spin = 'spin' in schema
            tensor = header(frame, 'spin_virial' if spin else 'virial', 9)
            for d in range(9) if spin else (0, 1, 2, 4, 5, 8):
                value = math.fsum(frame['data']['virial'][d::9])
                exact(abs(value - tensor[d]) < n * 1e-8, f'{path}: wrong XYZ virial component {d}')
    restart, = frames(path / 'restart.xyz')
    check_identity(restart, initial, range(n), restart_schema)
    for field in restart_schema:
        exact(restart['data'][field] == states[-1]['data'][field], f'{path}: restart {field}')
    return initial, states


def check_crossings(initial, frame, p, axis):
    d = 'xyz'.index(axis)
    length = lattice(initial)[4 * d]
    bins = math.floor(length / 3.5)
    before = initial['data']['pos'][d::3]
    after = frame['data']['unwrapped_position'][d::3]
    for k in range(1, p + 1):
        edge = (k * bins // p) * length / bins
        exact(any(x < edge < y for x, y in zip(before, after)), f'Missing {axis} crossing at {edge}')


def check_run(directory, initial, spec):
    """Check each executable independently before any baseline comparison."""
    directory = Path(directory)
    n = initial['n']
    metrics = {}
    if spec['kind'] == 'energy':
        rows = thermo_rows(directory / 'thermo.out', spec['samples'])
        exact(all(r[0] >= 0 and r[1] >= 0 for r in rows), 'Negative temperature or kinetic energy')
        energy = [(r[1] + r[2]) / n for r in rows]
        drift = [x - energy[0] for x in energy]
        metrics['NVE_drift_eV_per_atom'] = metric(drift, [0.0] * len(drift),
                                                  *TOLERANCES[spec['name']])
        exact(not (directory / 'state.xyz').exists(), 'Unexpected trajectory in energy run')
        return metrics

    times = spec['times']
    rows = thermo_rows(directory / 'thermo.out', len(times))
    full = list(frames(directory / 'state.xyz'))
    exact(len(full) == len(times), 'Wrong number of full-system frames')
    indices = list(range(n))
    for i, (frame, time, row) in enumerate(zip(full, times, rows)):
        check_identity(frame, initial, indices, SCHEMA)
        prefix = 'frame:{}:'.format(i)
        metrics[prefix + 'time_fs'] = metric(header(frame, 'time', 1), [time], 1e-8)
        box = lattice(frame)
        if not spec['changing_box']:
            metrics[prefix + 'fixed_box'] = metric(box, lattice(initial), 1e-10)
        metrics[prefix + 'thermo_box'] = metric(box, row[9:], 1e-9, 5e-11)
        data = frame['data']
        pe = math.fsum(data['potential'])
        ke = .5 * math.fsum(data['mass'][j] * (data['vel'][3 * j + d] * 10.18051) ** 2
                             for j in range(n) for d in range(3))
        metrics[prefix + 'potential_sum'] = metric([pe / n], [row[2] / n], 1e-8, 5e-11)
        metrics[prefix + 'header_energy'] = metric([pe / n], [header(frame, 'energy', 1)[0] / n], 1e-8)
        # Berendsen thermo is evaluated before velocity rescaling, whereas
        # dump_xyz sees the rescaled velocities. Honor that established timing.
        temperature = row[0]
        expected_ke = row[1]
        if 'berendsen' in spec:
            settings = spec['berendsen']
            temperature += (settings['temperature'] - temperature) / settings['tau']
            expected_ke = 1.5 * n * 8.617343e-5 * temperature
        metrics[prefix + 'kinetic_sum'] = metric([ke / n], [expected_ke / n], 1e-7, 1e-8)
        metrics[prefix + 'temperature_from_ke'] = metric([2 * ke / (3 * n * 8.617343e-5)],
                                                         [temperature], 1e-5, 1e-8)
        total_virial = header(frame, 'virial', 9)
        # The header is symmetric; its upper triangle is the sum of the matching
        # per-atom components. Do not assume per-atom tensors are symmetric.
        for d in (0, 1, 2, 4, 5, 8):
            metrics[prefix + 'virial_sum:{}'.format(d)] = metric(
                [math.fsum(data['virial'][d::9]) / n], [total_virial[d] / n], 1e-8)
        stress = header(frame, 'stress', 9)
        for tensor in (stress, total_virial):
            exact(all(tensor[a] == tensor[b] for a, b in ((1, 3), (2, 6), (5, 7))),
                  prefix + 'asymmetric header tensor')
        metrics[prefix + 'stress_GPa'] = metric([160.2177 * stress[k] for k in (0, 4, 8, 5, 2, 1)],
                                                row[3:9], 1e-8, 1e-9)
        metrics[prefix + 'net_force_per_atom'] = metric(
            [math.fsum(data['force'][d::3]) / n for d in range(3)], [0.0] * 3, 1e-5)

    if spec['selected']:
        selected = list(frames(directory / 'selected.xyz'))
        exact(len(selected) == len(full), 'Wrong number of group frames')
        ids = [i for i, g in enumerate(initial['data']['group']) if g == 1]
        for i, (part, whole) in enumerate(zip(selected, full)):
            check_identity(part, initial, ids, SCHEMA)
            exact(part['meta'] == whole['meta'], 'Group/full header mismatch')
            for key, (_, width) in SCHEMA.items():
                exact(list(part['data'][key]) == select(whole['data'][key], ids, width),
                      'Group selection mismatch: frame {} {}'.format(i, key))
    restart = list(frames(directory / 'restart.xyz'))
    exact(len(restart) == 1, 'Restart should contain exactly one frame')
    check_identity(restart[0], initial, indices, RESTART_SCHEMA)
    for key in ('pos', 'vel'):
        metrics['restart:' + key] = metric(restart[0]['data'][key], full[-1]['data'][key], 1e-10)
    metrics['restart:box'] = metric(lattice(restart[0]), lattice(full[-1]), 1e-10)

    if spec['name'] == 'migration':
        p = spec['partitions']
        length = lattice(initial)[0]
        bins = int(length / 3.5)
        exact(bins >= 8 * p, 'Migration box is too small')
        edges = [length * (k * bins // p) / bins for k in range(1, p)]
        before = initial['data']['pos'][::3]
        after = full[-1]['data']['unwrapped_position'][::3]
        exact(any(x < 0 for x in after), 'No periodic crossing')
        for edge in edges:
            exact(any(b < edge <= a for a, b in zip(before, after)),
                  f'No internal crossing at {edge}')
    return metrics


def require_metrics(metrics):
    exact(metrics, 'No numerical checks performed')
    for key, result in metrics.items():
        if result['exceedances']:
            raise CheckError(f'{key}: {result}')


def check_files(case, directory, p):
    for filename in case.outputs:
        path = directory / filename
        exact(path.is_file() and path.stat().st_size, f'Missing or empty {path}')
    if case.spec.get('kind') in ('short', 'energy'):
        initial, = frames(directory / 'model.xyz')
        require_metrics(check_run(directory, initial, case.spec))
    if case.verify:
        case.verify(directory, p)


def compare_frame(a, b, label, limits, continuation=False):
    exact(a['n'] == b['n'] and a['schema'] == b['schema'], label + ' schema mismatch')
    exact(a['meta'].get('pbc') == b['meta'].get('pbc'), label + ' changed PBC')
    results = {label + ':box': metric(lattice(a), lattice(b), *TOLERANCES['box'])}
    if ('time' in a['meta'] or 'time' in b['meta']) and not continuation:
        results[label + ':time'] = metric(header(a, 'time', 1), header(b, 'time', 1), 1e-8)
    if 'max_gamma' in a['meta'] or 'max_gamma' in b['meta']:
        results[label + ':max_gamma'] = metric(header(a, 'max_gamma', 1), header(b, 'max_gamma', 1), *limits)
    for key, width, scale, field in (('energy', 1, 1 / b['n'], 'potential'),
                                     ('virial', 9, 1 / b['n'], 'virial'),
                                     ('stress', 9, 160.2177, 'pressure')):
        if 'time' in b['meta'] or key in b['meta'] or key in a['meta']:
            results[label + ':' + key] = metric([x * scale for x in header(a, key, width)],
                                                [x * scale for x in header(b, key, width)],
                                                *TOLERANCES[field])
    if 'spin_virial' in a['meta'] or 'spin_virial' in b['meta']:
        results[label + ':spin_virial'] = metric([x / a['n'] for x in header(a, 'spin_virial', 9)],
                                                [x / b['n'] for x in header(b, 'spin_virial', 9)],
                                                *TOLERANCES['virial'])
    for field, (kind, width) in b['schema'].items():
        if continuation and field == 'unwrapped_position':
            continue
        left, right = a['data'][field], b['data'][field]
        name = label + ':' + field
        if kind != 'R' or field == 'mass':
            exact(left == right, name + ' identity or order changed')
            continue
        result = metric(left, right, *TOLERANCES.get(field, limits))
        for item in result['first_mismatches']:
            atom, component = divmod(item['index'], width)
            item.update(atom=atom + 1, component=component + 1)
        results[name] = result
    return results


def compare_xyz(left, right, limits, count=None):
    results = {}
    n = 0
    for n, (a, b) in enumerate(zip_longest(frames(left), frames(right)), 1):
        exact(a and b, f'{left}: frame counts differ')
        results.update(compare_frame(a, b, f'{left.name}:frame{n}', limits))
    exact(n and count in (None, n), f'{left}: expected {count} frames, found {n}')
    return results


def compare_thermo(left, right, count, energy):
    a, b = thermo_rows(left, count), thermo_rows(right, count)
    exact(len(a) == len(b), f'{left}: thermo row counts differ')
    if energy:
        return {'first_sample_eV_per_atom': metric([(a[0][1] + a[0][2]) / energy],
                                                   [(b[0][1] + b[0][2]) / energy],
                                                   *TOLERANCES['potential'])}
    result = {}
    atoms = re.findall(r'^# num_atoms (\d+)', right.read_text(), re.M)
    factor = max(1, int(atoms[0])) if atoms else 1
    for d in range(18):
        field = 'temperature' if d == 0 else ('potential' if d < 3 else ('pressure' if d < 9 else 'box'))
        scale = factor if d in (1, 2) else 1
        result[f'thermo:column{d+1}'] = metric([r[d] / scale for r in a], [r[d] / scale for r in b],
                                               *TOLERANCES[field])
    return result


NUMERIC = re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
NONFINITE = re.compile(r'(?i)\b(?:nan|inf|infinity)\b')
TABLES = {
    'msd.out', 'sdc.out', 'mvac.out', 'dos.out', 'ic.out', 'compute.out', 'compute_chunk.out',
    'hac.out', 'shc.out', 'kappa.out', 'onsager.out', 'viscosity.out', 'pxx_hist.txt',
    'pyy_hist.txt', 'pzz_hist.txt'
}


def table_limits(filename):
    if filename in ('msd.out', 'sdc.out', 'mvac.out', 'dos.out', 'ic.out'):
        return 1e-10, 5e-5
    if filename in ('compute.out', 'compute_chunk.out'):
        return .002, 2e-5
    if filename in ('hac.out', 'shc.out', 'kappa.out', 'onsager.out', 'viscosity.out'):
        return 1e-6, .002
    if filename.startswith(('pxx_', 'pyy_', 'pzz_')):
        return .003, 2e-5
    return 2e-6, 2e-5


def compare_text(left, right, limits):
    a, b = left.read_text(), right.read_text()
    for data in (a, b):
        exact(data.strip() and not NONFINITE.search(data), f'{left.name}: missing or nonfinite data')
    exact([s.split() for s in NUMERIC.sub('@', a).splitlines()] ==
          [s.split() for s in NUMERIC.sub('@', b).splitlines()], f'{left.name}: output structure differs')
    if left.name in TABLES:
        tables = []
        for data in (a, b):
            rows = [numbers(s.split(), left.name) for s in data.splitlines()
                    if s.strip() and not s.strip().startswith(('#', 'step =', 'ql'))]
            exact(rows and all(len(r) == len(rows[0]) for r in rows), f'{left}: empty or ragged table')
            tables.append(list(zip(*rows)))
        exact(len(tables[0]) == len(tables[1]), f'{left}: column counts differ')
        atol, rtol = limits
        return {f'{left.name}:column{i}': metric(x, y, atol + rtol * max(map(abs, y)))
                for i, (x, y) in enumerate(zip(*tables), 1)}
    return {left.name: metric(numbers(NUMERIC.findall(a), left.name),
                              numbers(NUMERIC.findall(b), right.name), *limits)}


def sample_counts(case):
    counts, intervals = {}, {}
    if case.kind == 'fallback':
        return counts
    for line in case.files['run.in'].splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == 'dump_xyz':
            intervals[t[2]] = int(t[1])
        elif t[0] == 'dump_thermo':
            intervals['thermo.out'] = int(t[1])
        elif t[0] == 'run':
            for key, interval in intervals.items():
                counts[key] = counts.get(key, 0) + int(t[1]) // interval
            intervals.clear()
    return {k: v * case.spec.get('executions', 1) for k, v in counts.items()}


def compare_outputs(case, candidate, reference, outputs=None):
    counts = sample_counts(case)
    results = {}
    for filename in case.outputs if outputs is None else outputs:
        left, right = candidate / filename, reference / filename
        limits = case.limits.get(filename, table_limits(filename))
        if filename == 'thermo.out':
            energy = 0
            if case.spec.get('kind') == 'energy':
                energy = next(frames(reference / 'model.xyz'))['n']
            results.update(compare_thermo(left, right, counts.get(filename), energy))
        elif filename.endswith('.xyz'):
            count = 1 if filename == 'restart.xyz' else counts.get(filename)
            results.update(compare_xyz(left, right, limits, count))
        elif filename.endswith('.nc'):
            from measurements import compare_netcdf
            results.update(compare_netcdf(candidate, reference))
        else:
            results.update(compare_text(left, right, limits))
    return results
