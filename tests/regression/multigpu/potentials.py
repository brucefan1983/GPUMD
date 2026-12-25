import json
import random

from checks import TOLERANCES, exact, frames, metric, numbers, thermo_rows
from specs import Case
from systems import silicon


def trajectory(name, files, commands, outputs=(), group='potentials', **options):
    lines = []
    for command in commands:
        if command.startswith('run '):
            steps = command.split()[1]
            lines.extend(['dump_thermo 1', 'dump_restart ' + steps,
                          f'dump_xyz {steps} state.xyz precision double mass velocity force potential virial'])
        lines.append(command)
    inputs = dict(files)
    inputs['run.in'] = '\n'.join(lines) + '\n'
    return Case(name, group, inputs, ('state.xyz', 'restart.xyz', 'thermo.out') + outputs, **options)


def ilp_migration():
    lines = ['36', 'pbc="T T F" Lattice="207 0 0 0 40 0 0 0 20" '
             'Properties=species:S:1:pos:R:3:vel:R:3:group:I:1']
    ring = ((0, 0), (.71, 1.23), (2.13, 1.23), (2.84, 0), (2.13, -1.23), (.71, -1.23))
    for edge in (69, 103.5, 138):
        for layer, vx in enumerate((.02, -.02)):
            for dx, dy in ring:
                x = edge - .001 + dx + .2 * layer
                lines.append(f'C {x} {20 + dy} {8 + 3.35 * layer} {vx} 0 0 {layer}')
    return '\n'.join(lines) + '\n'


def check_ilp_migration(path, p):
    for name, counts in (('model.xyz', (13, 25, 35)), ('state.xyz', (12, 24, 36))):
        frame, = frames(path / name)
        x = frame['data']['pos'][::3]
        owned = sum(v < 103.5 for v in x)
        local = (sum(v < 138 for v in x), sum(v >= 69 for v in x))
        exact((owned, *local) == counts, f'{path}: unexpected ILP ownership or halo size in {name}')


def ilp_cases(name, files, commands):
    filename = commands[1].split()[1]
    lines = files[filename].read_text().splitlines()
    pairs = int(lines[0].split()[1]) ** 2
    parameters = [line.rsplit(maxsplit=2) for line in lines[-pairs:]]
    exact(all(float(row[-1]) == 16 for row in parameters), f'{filename}: unexpected ILP cutoff')
    inputs = {**files, 'run.in': '\n'.join(commands) + '\n'}
    for key, cutoffs in (('intralayer', '2.0 2.0'), ('normal', '17.0 16.0')):
        invalid = lines[:-pairs] + [row[0] + ' ' + cutoffs for row in parameters]
        yield Case(name + '_' + key + '_limit', 'potentials', {**inputs, filename: '\n'.join(invalid) + '\n'},
                   outputs=(), partitions=(2,), kind='reject',
                   reason=f'ILP {key} cutoff exceeds the maximum interlayer cutoff')
    if name != 'ilp_nep':
        copies = '25 9 1' if name == 'ilp_tersoff' else '23 13 1'
        short = lines[:-pairs] + [f'{row[0]} {row[1]} 6.5' for row in parameters]
        yield trajectory(name + '_cutoff', {**files, filename: '\n'.join(short) + '\n'},
                         ['replicate ' + copies] + commands[1:], partitions=(2,), maximum=2)
        return

    model = 'C_2024_NEP4.txt'
    nep = files[model].read_text()
    for key, capacity in (('radial', '1 71'), ('angular', '358 1')):
        tiny = nep.replace('cutoff 7 4 358 71', 'cutoff 7 4 ' + capacity, 1)
        exact(tiny != nep, f'{model}: unexpected NEP cutoff')
        yield Case('ilp_nep_' + key + '_overflow', 'potentials', {**inputs, model: tiny},
                   outputs=(), partitions=(2,), kind='reject', reason='NEP ' + key + ' neighbor count')
    yield trajectory('ilp_nep_migration', {**files, 'model.xyz': ilp_migration()},
                     [commands[1], 'time_step .02', 'ensemble nve', 'run 4'],
                     partitions=(2,), maximum=2, verify=check_ilp_migration)


def classical(repo):
    package = repo / 'tests/regression'
    fixtures = json.loads((package / 'gpumd/manifest.json').read_text())['fixtures']
    roots = {'repo': repo, 'package': package}
    for name, fixture, copies, descriptor in (
            ('eam_zhou', 'cu', '28 2 2', 'potential.txt'),
            ('eam_dai', 't10_eam_dai_cu', '13 1 1', 'potential.txt'),
            ('eam_alloy', 't10_eam_alloy_cuni', '16 1 1', 'potential.txt x'),
            ('adp', 't10_adp_ta', '15 1 1', 'potential.txt'),
            ('meam', 't10_meam_ge', '11 1 1', 'potential.txt x'),
            ('sw', 't10_sw_si', '10 1 1', 'potential.txt'),
            ('tersoff_1989', 't10_tersoff_1989_si', '9 1 1', 'potential.txt'),
            ('tersoff_1988', 't10_tersoff_1988_c', '8 1 1', 'potential.txt'),
            ('ilp_nep', 'ilp_nep_graphene', '224 9 1', 'ilp_nep.txt bilayer_graphene_map_nep.txt'),
            ('ilp_tersoff', 'ilp_tersoff_graphene', '224 9 1', 'ilp_tersoff.txt tersoff_params.txt'),
            ('ilp_sw', 'ilp_tmd_sw_mos2', '204 13 1', 'sw_ilp.txt sw_params.txt')):
        files = {}
        for item in fixtures[fixture]['stage']:
            origin, path = item['source'].split(':', 1)
            files[item['target']] = roots[origin] / path
        commands = ['replicate ' + copies, 'potential ' + descriptor, 'velocity 75 seed 113',
                    'time_step .02', 'ensemble nve', 'run 2']
        counts = (2, 3, 4) if name == 'meam' else (2, 3)
        if name.startswith('ilp_'):
            counts = (2, 3, 4, 8)
            yield from ilp_cases(name, files, commands)
        yield trajectory(name, files, commands, partitions=counts, quick=name == 'eam_alloy')

    files = {'model.xyz': silicon('y', nx=44, sparse=True, crossing=True),
             'lj.txt': 'lj 1 Si\n0.1 2.1 4.5\n'}
    commands = ['potential lj.txt y', 'time_step .25', 'ensemble nve', 'run 3', 'ensemble nve', 'run 2']
    yield trajectory('lj_migration', files, commands, partitions=(2, 3, 4), axis='y', quick=True)


def temperature_model(potential):
    header, params = potential.split('@ parameters 3093\n')
    weights, scaler = params.split('@ q_scaler 55\n')
    weights = weights.split()
    exact(len(weights) == 3093 and len(scaler.split()) == 55, 'Unexpected Si NEP dimensions')
    expanded = []
    for i in range(50):
        expanded.extend(weights[i * 55:(i + 1) * 55])
        expanded.append('.01')
    expanded.extend(weights[2750:])
    return (header.replace('model nep\n', 'model nep_temperature\n') +
            '@ parameters 3143\n' + '\n'.join(expanded) + '\n@ q_scaler 56\n' + scaler.strip() + '\n.001\n')


def check_average(path, control):
    average, = frames(path / 'state.xyz')
    total, = frames(control / 'state.xyz')
    for key in ('potential', 'force', 'virial'):
        expected = [.5 * v for v in total['data'][key]]
        result = metric(average['data'][key], expected, *TOLERANCES[key])
        exact(not result['exceedances'], f'{path}: wrong average {key}: {result}')


def nep_models(potential, p):
    zbl = potential.replace('model nep\n', 'model nep\nzbl 1 3\n')
    flexible = potential.replace('model nep\n', 'model nep\nzbl 0 0\n')
    flexible += '\n@ zbl_parameters 10\n1\n3\n.1818\n3.2\n.5099\n.9423\n.2802\n.4029\n.02817\n.2016\n'
    model = silicon(crossing=True)
    for name, nep, ensemble in (('zbl', zbl, 'nve'), ('flexible_zbl', flexible, 'nve'),
                                ('temperature', temperature_model(potential), 'nvt_ber 300 500 100')):
        files = {'model.xyz': model, 'nep.txt': nep}
        commands = ['potential nep.txt', 'time_step .05', 'ensemble ' + ensemble, 'run 4']
        yield trajectory(name, files, commands, partitions=(2, 3))

    larger = zbl.replace('cutoff 5 5 53 53', 'cutoff 5.7 5.7 96 96')
    exact(larger != zbl and zbl != potential, 'Unexpected Si NEP header')
    files = {'model.xyz': silicon(nx=44, crossing=True), 'nep.txt': potential, 'second.txt': larger}
    pair = ['potential nep.txt', 'potential second.txt']
    for name, mode, order, comparison in (
            ('sum', 'sum', pair, {}),
            ('sum_reversed', 'sum', pair[::-1], {'control': 'sum'}),
            ('average', 'average', pair, {'control': 'sum', 'compare_control': check_average})):
        commands = order + ['potential_mode ' + mode, 'time_step 1e-12', 'ensemble nve', 'run 1']
        yield trajectory(name, files, commands, partitions=(2, 3, 8), spec=comparison)
    small = silicon(nx=5 * p, length=25 * p)
    for name, order in (('sum_box_limit', pair), ('sum_reversed_box_limit', pair[::-1])):
        commands = order + ['potential_mode sum', 'ensemble nve', 'run 1']
        yield Case(name, 'potentials', {**files, 'model.xyz': small, 'run.in': '\n'.join(commands) + '\n'},
                   outputs=(), partitions=(2,), kind='reject', reason='at least 8 cells')


def check_dispersion(path, control):
    shift = thermo_rows(path / 'thermo.out', 4)[0][2] - thermo_rows(control / 'thermo.out', 4)[0][2]
    exact(shift < -1e-3, f'{path}: missing attractive DFT-D3 correction')


def dispersion(potential, p):
    protocol = ['time_step 1e-12', 'ensemble nve', 'run 1', 'time_step .25', 'ensemble nve', 'run 3']
    header, rest = potential.split('\n', 1)
    for mode, axis, cutoffs in (('bj', 'x', '6.4 3.7'), ('zero', 'z', '6 2.8')):
        model = silicon(axis, nx=52, crossing=True)
        files = {'model.xyz': model, 'nep.txt': potential}
        if mode == 'zero':
            files = {'model.xyz': model.replace('\nSi ', '\nsi '), 'nep.txt': header.lower() + '\n' + rest}
        control = 'd3_plain_' + mode
        counts = (2, 3, 8)
        yield trajectory(control, files, ['potential nep.txt'] + protocol, partitions=counts, axis=axis)
        commands = ['potential nep.txt', f'dftd3 pbe {cutoffs} {mode}'] + protocol
        yield trajectory('d3_' + mode, files, commands, partitions=counts, axis=axis,
                         kind='fallback', reason='dftd3.',
                         spec={'control': control, 'compare_control': check_dispersion})
    files = {'model.xyz': silicon(nx=6 * p, length=30 * p), 'nep.txt': potential,
             'run.in': 'potential nep.txt\ndftd3 pbe 6.4 3.7 bj\nensemble nve\nrun 1\n'}
    yield trajectory('d3_box_limit', files, files['run.in'].splitlines(), partitions=(2,),
                     kind='fallback', reason='dftd3.')


def auxiliary_model(kind, radius, seed, species='Si'):
    rng = random.Random(seed)
    size = len(species.split())
    count = (112 * size + 1) * (2 if kind == 'nep_polarizability' else 1) + 18 * size * size
    lines = [f'nep {size} {species}', 'format_version 1', 'model ' + kind,
             f'cutoff {radius} 4.5 100 80', 'n_max 2 2', 'basis_size 2 2', 'l_max 3 0 0', 'ann 8 0']
    if kind == 'nep':
        lines.append('energy_reference' + ' 0' * size)
    lines.append(f'@ parameters {count}')
    lines.extend(f'{rng.uniform(-.4, .4):.9e}' for i in range(count))
    lines.extend(['@ q_scaler 12'] + ['1'] * 12)
    return '\n'.join(lines) + '\n'


def diagonal_asi(scales):
    lines = []
    for element, scale in scales:
        lines.append(f'{element} 112 112')
        for i in range(112):
            lines.append(' '.join(scale if i == j else '0' for j in range(112)))
    return '\n'.join(lines) + '\n'


def table(path, count, columns):
    rows = [numbers(line.split(), str(path)) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]
    exact(len(rows) == count and all(len(row) == columns for row in rows), f'{path}: wrong table dimensions')
    return rows


def check_auxiliary(path, p):
    uncertainty = table(path / 'active.out', 4, 2)
    exact(all(row[1] > 0 for row in uncertainty), f'{path}: inactive auxiliary model')
    table(path / 'dipole.out', 4, 4)
    table(path / 'polarizability.out', 4, 7)


def check_identical(path, p):
    uncertainty = table(path / 'active.out', 2, 2)
    exact(max(abs(row[1]) for row in uncertainty) < 1e-6, f'{path}: identical models disagree')


def check_auxiliary_order(path, p):
    names = ('state', 'active', 'observer0', 'observer1', 'observer2')
    records = [list(frames(path / (name + '.xyz'))) for name in names]
    exact(all(len(rows) == 2 for rows in records), f'{path}: expected two evaluation frames')
    uncertainty = table(path / 'active.out', 2, 2)
    for step, (state, active, primary, first, second) in enumerate(zip(*records)):
        forces = [frame['data']['force'] for frame in (primary, first, second)]
        for frame in (state, active):
            result = metric(frame['data']['force'], forces[0], *TOLERANCES['force'])
            exact(not result['exceedances'], f'{path}: primary force was overwritten: {result}')
        expected = []
        for i in range(0, 3 * state['n'], 3):
            variance = 0.0
            for d in range(i, i + 3):
                mean = sum(field[d] for field in forces) / 3
                variance += sum((field[d] - mean) ** 2 for field in forces) / 3
            expected.append(variance ** .5)
        result = metric(active['data']['uncertainty'], expected, 1e-6)
        exact(not result['exceedances'] and abs(max(expected) - uncertainty[step][1]) < 1e-6,
              f'{path}: inconsistent auxiliary force statistics: {result}')


def auxiliary(potential, p):
    files = {'model.xyz': silicon(nx=44, crossing=True),
             'nep.txt': potential.replace('cutoff 5 5 53 53', 'cutoff 5.7 5.7 96 96'),
             'aux.txt': auxiliary_model('nep', 5.6, 401)}
    setup = ['potential nep.txt', 'time_step .15', 'ensemble nve']
    counts = (2, 3, 8)
    yield trajectory('auxiliary_plain', files, setup + ['run 4'], group='auxiliary', partitions=counts)
    observer = ['dump_observer 2 2 1 1 aux.txt']
    outputs = ('observer0.out', 'observer1.out', 'observer0.xyz', 'observer1.xyz')
    yield trajectory('auxiliary_observer', files, setup + observer + ['run 4'], outputs,
                     kind='fallback', reason='dump_observer.',
                     group='auxiliary', partitions=counts, limits={n: (3e-5, 3e-4) for n in outputs},
                     spec={'control': 'auxiliary_plain'})
    mixed = {**files, 'short.txt': auxiliary_model('nep', 4.7, 402)}
    counts_mixed = (2, 3)
    yield trajectory('auxiliary_order_plain', mixed, setup + ['run 1', 'ensemble nve', 'run 1'],
                     group='auxiliary', partitions=counts_mixed)
    active = 'active 1 1 1 1 0 '
    observe = 'dump_observer 1 1 1 1 '
    commands = setup + [active + 'short.txt aux.txt', observe + 'aux.txt short.txt', 'run 1',
                        'ensemble nve', observe + 'short.txt aux.txt', active + 'aux.txt short.txt', 'run 1']
    mixed_outputs = outputs + ('observer2.out', 'observer2.xyz', 'active.out', 'active.xyz')
    yield trajectory('auxiliary_order', mixed, commands, mixed_outputs, kind='fallback', reason='active.',
                     group='auxiliary',
                     partitions=counts_mixed, limits={n: (3e-5, 3e-4) for n in mixed_outputs},
                     verify=check_auxiliary_order, spec={'control': 'auxiliary_order_plain'})
    files.update({'dip.txt': auxiliary_model('nep_dipole', 5.5, 424),
                  'pol.txt': auxiliary_model('nep_polarizability', 5.3, 425),
                  'asi.txt': diagonal_asi([('Si', '1')])})
    commands = setup + ['active 1 1 1 1 0 aux.txt'] + observer + [
        'dump_dipole 1 dip.txt', 'dump_polarizability 1 pol.txt',
        'compute_extrapolation nep_file aux.txt asi_file asi.txt check_interval 1 dump_interval 2', 'run 4']
    outputs += ('active.out', 'active.xyz', 'dipole.out', 'polarizability.out', 'extrapolation_dump.xyz')
    limits = {name: (3e-5, 3e-4) for name in outputs}
    yield trajectory('auxiliary_nep', files, commands, outputs, kind='fallback', reason='active.',
                     group='auxiliary', partitions=counts,
                     limits=limits, verify=check_auxiliary, repeat=True, spec={'control': 'auxiliary_plain'})

    response = {'model.xyz': silicon(nx=24, crossing=True), 'lj.txt': 'lj 1 Si\n0.1 2.1 6.0\n',
                'dip.txt': files['dip.txt'], 'pol.txt': files['pol.txt']}
    commands = ['potential lj.txt', 'time_step .15', 'ensemble nve',
                'dump_dipole 1 dip.txt', 'dump_polarizability 1 pol.txt', 'run 3']
    outputs = ('dipole.out', 'polarizability.out')
    yield trajectory('response_lj', response, commands, outputs, kind='fallback', reason='dump_dipole.',
                     group='auxiliary',
                     partitions=(2, 3), limits={name: (3e-5, 3e-4) for name in outputs})
    yield trajectory('response_polarizability', response, commands[:3] + commands[4:],
                     ('polarizability.out',), group='auxiliary', partitions=(2,),
                     kind='fallback', reason='dump_polarizability.')
    tiny = files['dip.txt'].replace('100 80', '100 1', 1)
    yield Case('response_overflow', 'auxiliary',
               {**response, 'dip.txt': tiny, 'run.in': '\n'.join(commands) + '\n'},
               outputs=(), partitions=(2,), kind='reject', reason='NEP angular neighbor count')

    files['model.xyz'] = silicon(nx=44, sparse=True)
    files['nep.txt'] = files['aux.txt']
    files['pol.txt'] = auxiliary_model('nep_polarizability', 5.3, 428, 'H He Li Be B C N O F Ne Si')
    commands = setup + ['active 1 1 1 1 1 aux.txt', 'dump_observer 1 1 0 0', 'dump_polarizability 1 pol.txt',
                        'compute_extrapolation nep_file pol.txt asi_file asi.txt', 'run 2']
    outputs = ('active.out', 'observer.out', 'observer.xyz', 'polarizability.out', 'extrapolation_dump.xyz')
    yield trajectory('auxiliary_identity', files, commands, outputs, kind='fallback', reason='active.',
                     group='auxiliary', partitions=(2, 4, 8),
                     limits={name: (3e-5, 3e-4) for name in outputs}, verify=check_identical)
    files = {'model.xyz': silicon(nx=5 * p, length=25 * p), 'nep.txt': potential, 'aux.txt': files['aux.txt'],
             'run.in': 'potential nep.txt\nensemble nve\ndump_observer 1 1 0 1 aux.txt\nrun 1\n'}
    yield Case('auxiliary_wide', 'auxiliary', files, outputs=('observer0.out', 'observer1.out'), partitions=(2,),
               kind='fallback', reason='dump_observer.')


def check_exchange(path, p):
    records = list(frames(path / 'extrapolation_dump.xyz'))
    exact(len(records) == 4, f'{path}: missing gamma frames')
    sides = []
    for frame in records:
        gamma = frame['data']['gamma']
        exact(max(gamma[1::2]) < .001 < min(gamma[::2]), f'{path}: incorrect element-specific ASI')
        side = [x < 66.4 for x in frame['data']['pos'][::3]]
        exact(len(side) == 12 and sum(side) == 6, f'{path}: unbalanced exchange')
        sides.append(side)
    exact(sum(a != b for a, b in zip(sides[0], sides[-1])) == 2, f'{path}: missing exchange')


def exchange():
    lines = ['12', 'pbc="T T T" Lattice="132.8 0 0 0 30 0 0 0 30" '
             'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3']
    for i, x in enumerate((66.398125, 66.401875, 9.0, 34.0, 91.0, 116.0)):
        y = 20 if i == 1 else 7
        for j, element in enumerate(('Si', 'C')):
            offset = 2.45 + .035 * i
            dx = -j * offset if i == 0 else (1 - j) * offset if i == 1 else j * offset
            mass = 12.011 if j else 26.0 + i
            vx = .01 if (i, j) == (0, 0) else -.01 if (i, j) == (1, 1) else 0
            lines.append(f'{element} {x + dx} {y + j * (.72 + .03 * i)} {8 + j * .8} {mass} {vx} 0 0')
    files = {'model.xyz': '\n'.join(lines) + '\n', 'lj.txt': 'lj 2 Si C\n' + '.1 2.1 4.5\n' * 4,
             'aux.txt': auxiliary_model('nep', 5.6, 401, 'Si C'),
             'asi.txt': diagonal_asi([('Si', '1'), ('C', '.0001')])}
    commands = ['potential lj.txt', 'time_step .125', 'ensemble nve',
                'compute_extrapolation nep_file aux.txt asi_file asi.txt '
                'gamma_low 0 gamma_high 10000 check_interval 1 dump_interval 1', 'run 4']
    return trajectory('extrapolation_exchange', files, commands, ('extrapolation_dump.xyz',),
                      group='auxiliary', partitions=(2,), maximum=2, verify=check_exchange, quick=True,
                      kind='fallback', reason='compute_extrapolation.')


def cases(repo, p):
    p = max(p, 2)
    potential = (repo / 'potentials/nep/Si_2022_NEP4_3body.txt').read_text()
    yield from classical(repo)
    yield from nep_models(potential, p)
    yield from dispersion(potential, p)
    yield from auxiliary(potential, p)
    yield exchange()
