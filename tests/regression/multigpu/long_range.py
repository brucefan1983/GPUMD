from functools import partial
import math

from cases import ALL
from checks import (RESTART_SCHEMA, SCHEMA, check_crossings, check_identity, check_trajectory,
                    exact, frames, header, lattice, metric, select)
from integrators import verify_ti
from measurements import netcdf, table
from potentials import auxiliary_model, check_auxiliary_order, trajectory
from specs import Case, PROPERTIES
from systems import interfaces


def verify_fields(frame, p, axis, crossing):
    data = frame['data']
    q = data['charge']
    n = frame['n']
    exact(abs(math.fsum(q)) < 5e-7 * n and max(map(abs, q)) > .01, 'Missing or non-neutral charge')
    if crossing:
        d = 'xyz'.index(axis)
        length = lattice(frame)[4 * d]
        bins = math.floor(length / 3.5)
        first = (bins // p) * length / bins
        local = math.fsum(v for v, r in zip(q, data['pos'][d::3]) if r < first)
        exact(abs(local) > .001, 'Expected a non-neutral first partition')
    bec = data['bec']
    exact(max(map(abs, bec)) > .01, 'Missing Born effective charges')
    for d in range(9):
        exact(abs(math.fsum(bec[d::9])) < 2e-6 * n, f'BEC sum rule, component {d}')


def verify_dpdt(path, states):
    rows = table(path / 'dpdt.out', len(states), 7)
    integral = [0.0] * 3
    previous = 0.0
    for frame, row in zip(states, rows):
        data = frame['data']
        bec, vel = data['bec'], data['vel']
        t = header(frame, 'time', 1)[0]
        exact(t > previous and abs(t - row[0]) < 1e-8, f'{path}: wrong dpdt time')
        for d in range(3):
            current = math.fsum(bec[9 * i + 3 * d + j] * vel[3 * i + j]
                                for i in range(frame['n']) for j in range(3))
            integral[d] += current * (t - previous)
            for x, y in ((row[1 + d], current), (row[4 + d], integral[d])):
                exact(math.isclose(x, y, rel_tol=6e-6, abs_tol=1e-7), f'{path}: wrong dpdt column {d}')
        previous = t


def verify_long_range(model, axis, crossing, per_atom, path, p):
    schema = dict(SCHEMA)
    if not per_atom:
        del schema['virial']
    if model.startswith('qnep'):
        schema.update(charge=('R', 1), bec=('R', 9))
    initial, states = check_trajectory(path, schema, RESTART_SCHEMA)
    if crossing:
        check_crossings(initial, states[-1], p, axis)
    if 'charge' in schema:
        for frame in states:
            verify_fields(frame, p, axis, crossing)
    commands = (path / 'run.in').read_text()
    if 'group1.xyz' in commands:
        ids = [i for i, g in enumerate(initial['data']['group']) if g == 1]
        selected = list(frames(path / 'group1.xyz'))
        exact(0 < len(ids) < initial['n'] and len(selected) == len(states), f'{path}: wrong group frames')
        for sample, reference in zip(selected, states):
            check_identity(sample, initial, ids, schema)
            exact(sample['meta']['time'] == reference['meta']['time'], f'{path}: wrong group time')
            for key, (_, width) in schema.items():
                expected = select(reference['data'][key], ids, width)
                exact(list(sample['data'][key]) == expected, f'{path}: wrong group 1 {key}')
    if 'before.xyz' in commands:
        before, = frames(path / 'before.xyz')
        for field in ('charge', 'bec'):
            exact(before['data'][field] == states[0]['data'][field],
                  f'{path}: observer changed primary {field}')
    if 'compute_dpdt' in commands:
        verify_dpdt(path, states)
    if 'active ' in commands:
        rows = table(path / 'active.out', len(states), 2)
        exact(all(row[1] > 1e-5 for row in rows), f'{path}: active missed differing models')
        for filename in ('active.xyz', 'observer0.xyz', 'observer1.xyz'):
            exact(len(list(frames(path / filename))) == len(states), f'{path}: missing {filename} frames')
        if 'wide.txt' in commands:
            check_auxiliary_order(path, p)
    if 'deform yy' in commands:
        exact(lattice(initial)[4] < 20 < lattice(states[-1])[4], f'{path}: PPPM mesh did not grow')
    if 'change_box' in commands:
        lengths = [lattice(f)[0] for f in states]
        exact(len(lengths) == 3 and lengths[0] < lengths[1] and abs(lengths[2] - lengths[0]) < 1e-8,
              f'{path}: mesh resize did not change and restore the box')
    if 'dump_netcdf' in commands:
        _, records = netcdf(path / 'traj.nc')
        for field in ('charge', 'bec'):
            expected = [x for f in states for x in f['data'][field]]
            exact(not metric(records[field], expected, 1e-7, 1e-7)['exceedances'], f'{path}: NetCDF {field}')


def check_slab(path, control):
    current, = frames(path / 'state.xyz')
    base, = frames(control / 'state.xyz')
    box = lattice(current)
    q = current['data']['charge']
    z = current['data']['pos'][2::3]
    center = math.fsum(z) / len(q)
    moment = math.fsum(a * (b - center) for a, b in zip(q, z))
    expected = 2 * math.pi * 14.399645 * moment**2 / (box[0] * box[4] * box[8])
    actual = header(current, 'energy', 1)[0] - header(base, 'energy', 1)[0]
    exact(expected > .0001 and math.isclose(actual, expected, abs_tol=2e-5, rel_tol=1e-5),
          f'{path}: slab energy {actual}, expected {expected}')


def check_efield(path, control):
    current, = frames(path / 'state.xyz')
    base, = frames(control / 'state.xyz')
    data = current['data']
    for i, group in enumerate(data['group']):
        for d in range(3):
            if group:
                value = sum(data['bec'][9 * i + 3 * j + d] * e for j, e in enumerate((.1, -.2, .3)))
            else:
                value = data['charge'][i] * (.2, .1, -.3)[d]
            delta = data['force'][3 * i + d] - base['data']['force'][3 * i + d]
            exact(abs(value - delta) < 1e-5, f'{path}: electric field on atom {i}, component {d}')


def check_derivative(path, control, pppm=False):
    if pppm:
        for folder in (path, control):
            exact('PPPM mesh:' in (folder / 'run.log').read_text(errors='replace'),
                  f'{folder}: missing PPPM mesh')
    plus, = frames(path / 'state.xyz')
    minus, = frames(control / 'state.xyz')
    u, v = plus['data'], minus['data']
    delta = u['pos'][0] - v['pos'][0]
    derivative = (math.fsum(u['potential']) - math.fsum(v['potential'])) / delta
    force = .5 * (u['force'][0] + v['force'][0])
    exact(abs(force) > .005 and math.isclose(-derivative, force, abs_tol=.00012, rel_tol=.004),
          f'{path}: finite-difference force {-derivative}, expected {force}')


def displaced(p, shift):
    x = 3.5 * (9 * p + 1) + .25
    edge = 9 * x / (9 * p + 1)
    return (f'3\npbc="T T T" Lattice="{x} 0 0 0 18 0 0 0 18" '
            'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1\n'
            f'O {edge - 1 + shift} 8 8 16 0 0 0 0\n'
            f'H {edge + .25} 8.5 8.2 1 0 0 0 1\n'
            f'H {edge - 4.1} 9.5 8.6 1.01 0 0 0 1\n')


def cases(repo, p):
    p = max(p, 2)
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    models = {k: fixtures / f'potentials/t10_{k}.txt' for k in ('qnep3', 'nep_vdw', 'qnep3_vdw')}
    qnep = models['qnep3'].read_text()
    for i in (1, 2):
        model = f'qnep{i}'
        models[model] = qnep.replace('model qnep3', 'model ' + model, 1)
        files = {'model.xyz': fixtures / 'systems/qnep_batio3_group0.xyz',
                 'nep.txt': repo / f'tests/pytest/fixtures/models/qnep_mode{i}_BaTiO3.txt'}
        commands = [f'replicate {4 * p} 2 2', 'potential nep.txt', 'velocity 300 seed 3141',
                    'time_step 1e-12', 'ensemble nve', 'run 1']
        yield trajectory(model + '_batio3', files, commands, group='long_range', partitions=(2,))

    def case(name, model='qnep3_vdw', method='pppm', axis='x', xyz=None, counts=(3,), actions=(),
             outputs=(), extra=None, prefix=(), ensemble='nve', steps=2, dt='.05', per_atom=True,
             quick=False, crossing=False, resize=False, spec=None, feature='', repeat=False, fallback=''):
        if method == 'ewald' and not fallback:
            fallback = 'kspace ewald.'
        fields = PROPERTIES if per_atom else PROPERTIES.replace(' virial', '')
        if model.startswith('qnep'):
            fields += ' charge bec'
        commands = ['potential nep.txt', *prefix, 'kspace ' + method, 'time_step ' + dt]
        segment = ['ensemble ' + ensemble, *actions, 'dump_thermo 1', f'dump_restart {steps}',
                   f'dump_xyz 1 state.xyz {fields}', f'run {steps}']
        commands += segment
        if resize:
            commands += ['change_box 16 0 0'] + segment + ['change_box -16 0 0'] + segment
        files = {'model.xyz': xyz or interfaces(p, axis), 'nep.txt': models[model],
                 'run.in': '\n'.join(commands) + '\n', **(extra or {})}
        limits = {f: (3e-5, 3e-4) for f in outputs if f.startswith(('observer', 'active'))}
        return Case(name, 'long_range', files, ('state.xyz', 'restart.xyz', 'thermo.out') + outputs,
                    counts, axis, quick=quick, feature=feature, spec=spec or {}, limits=limits,
                    kind='fallback' if fallback else 'distributed', reason=fallback,
                    verify=partial(verify_long_range, model, axis, crossing, per_atom), repeat=repeat)

    for model in models:
        for method in ('ewald', 'pppm'):
            counts = ALL if model == 'qnep3_vdw' else (2, 3)
            yield case(model + '_' + method, model, method, crossing=True, counts=counts,
                       quick=model == 'qnep3_vdw' or model == 'qnep1' and method == 'pppm')
        yield case(model + '_global', model, 'pppm 1.3', axis='y', per_atom=False)
    for axis in ('y', 'z'):
        yield case('pppm_axis_' + axis, axis=axis, method='pppm .73',
                   xyz=interfaces(p, axis, skew=True), counts=(2, 3, 5, 7, 8))
    for method in ('ewald', 'pppm'):
        yield case(method + '_empty', method=method, xyz=interfaces(p, empty=True), counts=(2, 3, 8))
        model = 'qnep3' if method == 'ewald' else 'qnep3_vdw'
        base = method + '_periodic'
        yield case(base, model, method, steps=1, dt='1e-12', counts=(2, 3))
        slab = interfaces(p).replace('T T T', 'T T F')
        yield case(method + '_slab', model, method, xyz=slab, steps=1, dt='1e-12', counts=(2, 3),
                   spec=dict(control=base, compare_control=check_slab))
    yield case('pppm_empty_global', xyz=interfaces(p, empty=True), counts=(2, 3, 8), per_atom=False)
    yield case('pppm_resize', steps=1, counts=(2, 3, 8), resize=True)
    yield case('pppm_vdw_deform', 'nep_vdw', 'pppm 1', counts=(2, 3), steps=3,
               actions=('deform yy 1',), per_atom=False)
    yield case('pppm_npt', ensemble='npt_ber 300 310 100 0 100 1000', steps=4, per_atom=False)
    yield case('qnep_d3', 'qnep3', prefix=('dftd3 pbe 6.4 3.7',), fallback='dftd3.')
    yield case('qnep_efield', dt='1e-12', steps=1, counts=(2, 3),
               actions=('add_efield 0 0 .2 .1 -.3 charge', 'add_efield 0 1 .1 -.2 .3 bec'),
               spec=dict(control='pppm_periodic', compare_control=check_efield))
    yield case('qnep_dpdt', actions=('compute_dpdt 1',), outputs=('dpdt.out',),
               steps=4, counts=(2, 3, 8), quick=True, repeat=True)
    yield case('qnep_group_charge_bec', method='pppm', counts=(2, 3, 8), crossing=True,
               actions=(f'dump_xyz 1 group1.xyz group 0 1 {PROPERTIES} charge bec',),
               outputs=('group1.xyz',), spec=dict(control='qnep3_vdw_pppm'))
    yield case('qnep_netcdf', actions=(f'dump_netcdf 1 traj.nc {PROPERTIES} charge bec',),
               outputs=('traj.nc',), feature='netcdf')
    for model in models:
        name = model + '_derivative'
        yield case(name + '_minus', model, 'ewald', xyz=displaced(p, -.025), steps=1, counts=(2,), dt='1e-12')
        yield case(name, model, 'ewald', xyz=displaced(p, .025), steps=1, counts=(2,), dt='1e-12',
                   spec=dict(control=name + '_minus', compare_control=check_derivative))

    for shift, suffix in ((-.025, '_minus'), (.025, '')):
        control = {} if suffix else dict(
            control='qnep1_pppm_derivative_minus', compare_control=partial(check_derivative, pppm=True))
        yield case('qnep1_pppm_derivative' + suffix, 'qnep1', 'pppm .25', xyz=displaced(p, shift),
                   steps=1, counts=(2, 3, 8), dt='1e-12', spec=control)
    models['nep'] = auxiliary_model('nep', 5.5, 671, 'H O')
    extra = {'aux.txt': qnep.replace('\n1.4\n', '\n.95\n').replace('\n-1.6\n', '\n-1.1\n')}
    yield case('qnep_mixed', prefix=('potential aux.txt', 'potential_mode average'),
               extra={'aux.txt': models['nep']}, counts=(2, 3))
    yield case('qnep_mixed_nep_first', 'nep', prefix=('potential aux.txt', 'potential_mode average'),
               extra={'aux.txt': models['qnep3_vdw']}, counts=(2, 3))
    yield case('qnep_average', prefix=('potential aux.txt', 'potential_mode average'), extra=extra)
    actions = ('active 1 1 1 1 0 aux.txt', 'dump_observer 1 1 1 1 aux.txt')
    outputs = ('active.out', 'active.xyz', 'observer0.out', 'observer1.out', 'observer0.xyz', 'observer1.xyz')
    yield case('qnep_observer_active', extra=extra, actions=actions, outputs=outputs, fallback='active.',
               counts=ALL, spec=dict(control='qnep3_vdw_pppm'), quick=True)
    frames_before = (f'dump_xyz 1 before.xyz {PROPERTIES} charge bec',
                     f'dump_xyz 1 before_group.xyz group 0 1 {PROPERTIES} charge bec')
    frames_after = (f'dump_xyz 1 group1.xyz group 0 1 {PROPERTIES} charge bec',)
    npt = 'npt_ber 300 310 100 30 100 100'
    yield case('qnep_npt_control', method='pppm', ensemble=npt, steps=1, counts=(2, 3))
    yield case('qnep_npt_observer_first', method='pppm', ensemble=npt, steps=1, counts=(2, 3),
               extra=extra, actions=actions, outputs=outputs, fallback='active.', spec=dict(control='qnep_npt_control'))
    yield case('qnep_observer_npt', method='pppm', ensemble=npt,
               steps=1, counts=(2, 3), extra=extra, actions=frames_before + actions + frames_after,
               fallback='active.',
               outputs=outputs + ('before.xyz', 'before_group.xyz', 'group1.xyz'))
    short = extra['aux.txt'].replace('cutoff 6 4 128 128', 'cutoff 5.5 4 128 128', 1)
    wide = models['qnep3_vdw'].read_text().replace('cutoff 6 4 128 128', 'cutoff 6.5 4 128 128', 1)
    exact('cutoff 5.5 ' in short and 'cutoff 6.5 ' in wide, 'Unexpected auxiliary qNEP cutoffs')
    yield case('qnep_auxiliary_cutoffs', method='pppm', counts=(2, 3), crossing=True,
               extra={'short.txt': short, 'wide.txt': wide},
               actions=('active 1 1 1 1 0 short.txt wide.txt', 'dump_observer 1 1 1 1 short.txt wide.txt'),
               outputs=outputs + ('observer2.out', 'observer2.xyz'), fallback='active.',
               spec=dict(control='qnep3_vdw_pppm'))
    commands = ['potential nep.txt', 'time_step .01', 'ensemble ti_nep temp 300 nep2 aux.txt tswitch 3 tequil 2',
                f'dump_xyz 10 state.xyz {PROPERTIES}', 'run 10']
    files = {'nep.txt': auxiliary_model('nep', 5.5, 671, 'H O'), 'aux.txt': models['qnep3'],
             'model.xyz': interfaces(p), 'run.in': '\n'.join(commands) + '\n'}
    yield Case('qnep_ti_nep', 'long_range', files, ('state.xyz', 'ti_nep.csv', 'ti_nep.yaml'),
               kind='fallback', reason='ensemble ti_nep.',
               verify=partial(verify_ti, kind='ti_nep', automatic=False, dimers=False))

    for keyword, action in zip(('active', 'dump_observer'), actions):
        commands = ['potential nep.txt', 'time_step .01', 'ensemble nve', action, 'run 1']
        yield Case('qnep_aux_' + keyword, 'long_range',
                   {**files, 'run.in': '\n'.join(commands) + '\n'},
                   ('active.out',) if keyword == 'active' else ('observer0.out', 'observer1.out'),
                   (2, 3), kind='fallback', reason=keyword + '.')

    def overflow(name, model, kind, combined=False):
        commands = ['potential nep.txt']
        # Only the central O has six neighbors within 4 A, one across the periodic boundary.
        xyz = (f'7\npbc="T T T" Lattice="{35 * p} 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3\n'
               f'O .5 10 10\nH {35 * p - 3} 10 10\nH 4 10 10\n'
               'H .5 6.5 10\nH .5 13.5 10\nH .5 10 6.5\nH .5 10 13.5\n')
        files = {'model.xyz': xyz, 'nep.txt': model}
        if combined:
            commands += ['potential aux.txt', 'potential_mode average']
            files['aux.txt'] = models['nep'].replace('100 80', '1 80', 1)
        commands += ['kspace pppm', 'time_step .05', 'ensemble nve', 'run 1']
        files['run.in'] = '\n'.join(commands) + '\n'
        return Case(name, 'long_range', files, (), (2,), kind='reject',
                    reason=f'NEP {kind} neighbor count for atom', spec=dict(neighbor_limit=5))

    for model, kind in (('qnep1', 'radial'), ('qnep2', 'angular'), ('qnep3', 'radial'),
                        ('qnep3_vdw', 'angular'), ('nep_vdw', 'radial')):
        value = models[model]
        text = value if isinstance(value, str) else value.read_text()
        limits = '1 128' if kind == 'radial' else '128 1'
        tiny = text.replace('cutoff 6 4 128 128', 'cutoff 6 4 ' + limits, 1)
        exact(tiny != text, 'Unexpected neighbor limits for ' + model)
        yield overflow(model + '_overflow', tiny, kind)
        if model == 'qnep3_vdw':
            yield overflow('qnep_mixed_overflow_radial', text, 'radial', combined=True)
            yield overflow('qnep_mixed_overflow_angular', tiny, 'angular', combined=True)

    slab = interfaces(p).replace('T T T', 'T T F')
    for name, model, xyz, reason in (
            ('vdw_open', 'nep_vdw', slab, 'Cannot use non-periodic boundaries for vdW NEP models.'),
            ('qnep_open', 'qnep3', slab.replace('T T F', 'T F T'), 'qNEP MD supports only'),
            ('qnep_gap', 'qnep3_vdw', interfaces(p, gap=False).replace('T T T', 'T T F'),
             'Slab vacuum gap must exceed')):
        files = {'nep.txt': models[model], 'model.xyz': xyz,
                 'run.in': 'potential nep.txt\ntime_step .05\nensemble nve\nrun 1\n'}
        yield Case(name, 'long_range', files, (), (2,), kind='reject', reason=reason)
