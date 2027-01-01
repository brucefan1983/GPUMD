import csv
from functools import partial
import math
import random

from checks import RESTART_SCHEMA, SCHEMA, check_identity, exact, frames, lattice, numbers, select, thermo_rows
from specs import Case, PROPERTIES
from systems import silicon


ALL = tuple(range(2, 9))
STATE = 'state.xyz'
DUMP = 'precision double mass velocity force potential virial'
TTM = 'ttm_electron_temperature.out'
NVT = 'nvt_ber 300 300 100'
GROUPS = 'compute 0 1 2 temperature potential force virial jp jk momentum'
LJ = 'lj 1 Si\n.1 2.1 4.5\n'


def additional_groups(model, metal=False):
    lines = model.splitlines()
    lines[1] = lines[1].replace(':group:I:1', ':group:I:2')
    for i, row in enumerate(lines[2:]):
        label = int(row.split()[-1] == '2') if metal else i % 4
        lines[i + 2] += f' {label}'
    return '\n'.join(lines) + '\n'


def verify_motion(initial, state, name, time):
    origin = initial['data']
    length = lattice(initial)[0]
    width = initial['schema']['group'][1]
    counts = [0, 0]
    for i, x in enumerate(origin['pos'][::3]):
        if name == 'wall_piston':
            group = 1 if x < 2 else 0 if x > length - 2 else 2
        else:
            group = int(origin['group'][(i + 1) * width - 1])
        if group > 1:
            continue
        counts[group] += 1
        for d in range(3):
            j = 3 * i + d
            speed = .0001 if group == 1 and d == 0 else 0
            exact(abs(state['pos'][j] - origin['pos'][j] - speed * time) < 1e-10,
                  f'{name} atom {i} constrained displacement')
            expected = speed if name == 'wall_piston' else 0
            exact(abs(state['vel'][j] - expected) < 1e-12, f'{name} atom {i} velocity')
    exact(all(counts), f'{name} missing fixed or moving atoms')


def check_fixed(initial, data, axes, name):
    frozen = [3 * i + d for i, g in enumerate(initial['data']['group']) if g == 0 for d in axes]
    exact(frozen and all(data['vel'][j] == 0 for j in frozen), f'{name} constrained velocity')
    exact(all(abs(data['unwrapped_position'][j] - initial['data']['pos'][j]) < 1e-10
              for j in frozen), f'{name} constrained displacement')
    return 3 * initial['n'] - len(frozen)


def verify_migration(path, initial, state, p, name):
    length = lattice(initial)[0]
    final_length = lattice(state)[0]
    bins = math.floor(length / 3)
    exact(math.floor(final_length / 3) == bins, f'{name} changed the partition grid')
    before = initial['data']['pos'][::3]
    after = state['data']['unwrapped_position'][::3]
    ids = range(initial['n'])
    if name == 'migration_fixed_z':
        rebuild, = frames(path / 'rebuild.xyz')
        check_identity(rebuild, initial, ids, dict(RESTART_SCHEMA, unwrapped_position=('R', 3)))
        close(float(rebuild['meta']['time']), 1.25, f'{name} rebuild time')
        close(float(state['meta']['time']), 1.5, f'{name} final time')
        data = rebuild['data']
        check_fixed(initial, data, (2,), name)
        groups = initial['data']['group']
        rows = (path / 'compute.out').read_text().splitlines()
        exact(len(rows) == 3, f'{name} group sample count')
        temperatures = numbers(rows[-1].split(), 'compute.out')
        for g in range(3):
            members = [i for i in ids if groups[i] == g]
            dof = len(members) * (2 if g == 0 else 3)
            ke = kinetic_energy(data, members) + kinetic_energy(state['data'], members)
            close(temperatures[g], ke / (dof * 8.617343e-5), f'{name} group {g} temperature')
        x = data['unwrapped_position'][::3]
        ids = [i for i in ids if groups[i] == 0
               and .5 < x[i] - before[i] < .5 * length and after[i] > x[i]]
        exact(ids, f'{name} no fixed atom exceeded half the skin before the final step')
        after = x
    exact(any(x >= final_length for x in after), f'{name} no periodic crossing')
    if p > 1:
        edges = [(i * bins // p) / bins for i in range(1, p)]
        exact(any(before[i] / length < edge <= after[i] / final_length < 1
                  for i in ids for edge in edges),
              f'{name} no internal crossing for P={p}')


def kinetic_energy(data, ids=None):
    if ids is None:
        ids = range(len(data['mass']))
    return .5 * math.fsum(data['mass'][i] * (data['vel'][3 * i + d] * 10.18051) ** 2
                          for i in ids for d in range(3))


def verify_md(path, p, name, time, ensemble, steps):
    initial, = frames(path / 'model.xyz')
    row, = thermo_rows(path / 'thermo.out', 1)
    state, = frames(path / STATE)
    if name in ('nvt_ber', 'nvt_bdp', 'nvt_nhc') or name.startswith(('npt_ber', 'npt_scr')):
        ke_per_kelvin = 1.5 * initial['n'] * 8.617343e-5
        exact(row[0] > 0, f'{name} invalid temperature')
        close(row[1], ke_per_kelvin * row[0], f'{name} sampled kinetic energy', 1e-8, 1e-8)
        if name == 'nvt_ber' or name.startswith('npt_ber'):
            start, end, tau = map(float, ensemble.split()[1:4])
            target = start + (end - start) * (steps - 1) / steps
            expected = row[1] + (ke_per_kelvin * target - row[1]) / tau
            ke = kinetic_energy(state['data'])
            close(ke, expected, f'{name} rescaled kinetic energy', 1e-8, 1e-8)
    restart, = frames(path / 'restart.xyz')
    for frame, schema in ((state, SCHEMA), (restart, RESTART_SCHEMA)):
        check_identity(frame, initial, range(initial['n']), dict(schema, group=initial['schema']['group']))
    for key in ('pos', 'vel'):
        exact(state['data'][key] == restart['data'][key], f'{path} restart {key}')
    if name in ('migration_fixed_z', 'fire_fixed_xy'):
        axes = (2,) if name == 'migration_fixed_z' else (0, 1)
        dof = check_fixed(initial, state['data'], axes, name)
        ke = kinetic_energy(state['data'])
        close(row[1], ke, f'{name} kinetic energy', 1e-8, 1e-8)
        close(row[0], 2 * ke / (dof * 8.617343e-5), f'{name} temperature', 1e-8, 1e-8)
    if name in ('fixed_moving', 'group_method', 'wall_piston'):
        verify_motion(initial, state['data'], name, time)
    if name in ('wall_mirror', 'wall_harmonic'):
        edge = lattice(initial)[0] - 20
        x = initial['data']['pos'][::3]
        vx = state['data']['vel'][::3]
        exact(any(v and r < edge for r, v in zip(x, vx)), f'{name} no mobile atoms')
        exact(any(r > edge for r in x) and all(v == 0 for r, v in zip(x, vx) if r > edge),
              f'{name} missing or moving fixed wall')
    if name == 'box':
        exact(lattice(initial) != lattice(state), f'{path} unchanged box')
    if name.startswith('migration_') or name == 'heat_lan_crossing':
        verify_migration(path, initial, state, p, name)


def verify_adaptive(path, p):
    previous, = frames(path / 'model.xyz')
    time = 0.0
    states = list(frames(path / STATE))
    exact(len(states) == 8, f'{path} missing adaptive steps')
    for frame in states:
        velocity = previous['data']['vel']
        fastest = max(math.hypot(*velocity[i:i + 3]) for i in range(0, len(velocity), 3))
        exact(fastest > .0004, f'{path} inactive distance limit')
        time += .0004 / fastest
        exact(abs(float(frame['meta']['time']) - time) < 1e-8, f'{path} incorrect adaptive time')
        previous = frame


def verify_ttm(path, p):
    lines = (path / TTM).read_text().splitlines()
    steps = [int(line.split()[2]) for line in lines if line.startswith('# step ')]
    exact(steps == list(range(7)), f'{path} incorrect TTM snapshot sequence')
    rows = [numbers(line.split(), TTM) for line in lines if line.strip() and not line.startswith('#')]
    grid = [[x, y, z] for z in (1, 2) for y in (1, 2) for x in range(1, 5)]
    exact(all(len(r) == 4 for r in rows) and [r[:3] for r in rows] == grid * 7,
          f'{path} incorrect electron grid')
    exact(max(abs(a[3] - b[3]) for a, b in zip(rows[:16], rows[-16:])) > 1e-5,
          f'{path} TTM electron grid did not evolve')


def integrators(potential):
    bulk = silicon()
    skew = silicon(skew=.25)
    slab = silicon(axis='y', pbc='F T T', width=6)
    moving = silicon(nx=54, length=289.5, crossing=True,
                     crossing_planes=(0, 32 / 96, 48 / 96, 68 / 96, 76 / 96))

    def md(name, ensemble='nve', actions=(), outputs=(), model=bulk, steps=4, dt='.05',
           prefix=(), partitions=(3,), quick=False, axis='x'):
        commands = ['potential nep.txt', 'time_step ' + dt, *prefix, 'ensemble ' + ensemble,
                    *actions, f'dump_thermo {steps}', f'dump_restart {steps}',
                    f'dump_xyz {steps} {STATE} {PROPERTIES}', f'run {steps}']
        files = {'model.xyz': model, 'nep.txt': potential, 'run.in': '\n'.join(commands) + '\n'}
        time = steps * float(dt)
        heat = ensemble.startswith('heat_')
        spec = dict(name=name, selected=False, kind='short', times=[time], changing_box=False) if heat else {}
        verify = partial(verify_md, name=name, time=time, ensemble=ensemble, steps=steps)
        limits = {'compute.out': (.002, 2e-5), 'compute_chunk.out': (.002, 2e-5),
                  'msd.out': (1e-10, 5e-5), 'cmass.out': (2e-6, 2e-5)}
        reason = {'global_correct': 'correct_velocity.', 'ramp_correct': 'velocity_ramp.',
                  'box': 'velocity_ramp.'}.get(name, '')
        return Case(name, 'integrators', files, (STATE, 'restart.xyz', 'thermo.out') + outputs,
                    kind='fallback' if reason else 'distributed', reason=reason,
                    partitions=partitions, axis=axis, minimum=1, quick=quick, verify=verify, spec=spec, repeat=name == 'nvt_lan',
                    limits={k: limits[k] for k in outputs if not k.endswith('.xyz')})

    for e in ('nvt_ber', 'nvt_nhc', 'nvt_bdp', 'nvt_lan', 'nvt_bao'):
        yield md(e, e + ' 300 320 100', quick=e == 'nvt_nhc')
    for e in ('npt_ber', 'npt_scr'):
        yield md(e, e + ' 300 300 100 0 100 1000')
        yield md(e + '_aniso', e + ' 300 300 100 0 0 0 100 100 100 1000')
        yield md(e + '_tri', e + ' 300 300 100 0 0 0 0 0 0 100 100 100 100 100 100 1000', model=skew)
    for e in ('nvt_mttk temp 300 320 tperiod 100',
              'npt_mttk temp 300 300 iso 0 0 tperiod 100 pperiod 1000',
              'nph_mttk iso 0 0 pperiod 1000', 'msst x 5 qmass 10000 mu 10 tscale 0.01',
              'nphug x 0 0 pperiod 1000'):
        yield md(e.split()[0], e)
    for e in ('wall_mirror vp .01', 'wall_harmonic vp .01 k 1', 'wall_piston vp .01 thickness 2'):
        yield md(e.split()[0], e, model=slab, axis='y')
    for e in ('heat_bdp 300 100 10 0 1', 'heat_nhc 300 100 10 0 1', 'heat_lan 300 100 10 0 1',
              'heat_nhc_power 300 100 .0001 0 1', 'heat_hybrid nhc lan 300 100 100 10 0 1'):
        yield md(e.split()[0], e, (GROUPS,), ('compute.out',))
    yield md('heat_region', 'heat_lan 300 100 10 0 .3 0 1 0 1 .6 .9 0 1 0 1',
             (GROUPS,), ('compute.out',))
    yield md('migration_heat', 'heat_lan 300 100 10 0 1', (GROUPS,), ('compute.out',),
             model=moving, steps=6, dt='.25', partitions=(2,), quick=True)
    lines = moving.splitlines()
    for i in range(2, len(lines)):
        fields = lines[i].split()
        fields[5] = str(float(fields[5]) + .45)
        lines[i] = ' '.join(fields)
    rebuild = 'dump_xyz 5 rebuild.xyz precision double mass velocity group_labels unwrapped_position'
    yield md('migration_fixed_z', actions=('fix 0 z', GROUPS, rebuild),
             outputs=('compute.out', 'rebuild.xyz'), model='\n'.join(lines) + '\n',
             steps=6, dt='.25', partitions=(2, 3))
    yield md('fixed_moving', NVT, ('fix 0', 'move 1 .0001 0 0'))
    yield md('group_method', NVT, ('fix 1 0', 'move 1 1 .0001 0 0', 'compute_cmass 1 group 1 2'),
             ('cmass.out',), model=additional_groups(bulk))
    yield md('global_correct', prefix=('correct_velocity 10',), steps=12, partitions=(2, 3))
    yield md('ramp_correct', prefix=('velocity_ramp vx -0.0001 0.0001 x 0 80 group 0 1',
                                     'correct_velocity 10 0'), steps=12)
    yield md('box', NVT, ('deform xx 0.001 xy 0.0001',),
             prefix=('ensemble nve', 'run 1', 'change_box .04 .02 .01', 'velocity_ramp vy 0 .0002 x 0 90'))
    yield md('sd', prefix=('minimize sd 1e-6 2',))
    yield md('fire', prefix=('minimize fire 1e-6 4',))
    yield md('fire_box', prefix=('minimize fire 1e-6 3 1 0',))
    yield md('fire_hydrostatic', prefix=('minimize fire 1e-6 3 1 1',))
    yield md('fire_fixed_xy', prefix=('fix 0 xy', 'minimize fire 1e-6 4'))
    yield md('sd_fixed', prefix=('fix 0', 'minimize sd 1e-6 2'))
    yield md('velocity_before_minimize', model=silicon(seeded=True),
             prefix=('velocity 300 seed 987', 'change_box .04 .013 .06', 'minimize fire 1e-6 2'))
    yield md('migration_nvt', 'nvt_lan 300 310 100',
             ('compute_cmass 1 group 0 1', 'compute_msd 1 4 all_groups 0'),
             ('cmass.out', 'msd.out'), model=moving, steps=6, partitions=ALL)
    yield md('migration_npt', 'npt_ber 300 300 100 0 100 1000',
             ('compute_chunk 1 2 bin/1d x lower 10 temperature density/number density/mass vx fx',
              'compute_cmass 1 group 0 1'), ('compute_chunk.out', 'cmass.out'), model=moving)
    yield md('heat_lan_crossing', 'heat_lan 300 100 10 0 1', (GROUPS,), ('compute.out',),
             model=moving, steps=6)
    for name, model, setup, steps, counts in (
            ('adaptive', silicon(crossing=True), 'time_step 1 .0004', (8,), (2,)),
            ('seeded', silicon(seeded=True), 'velocity 300 seed 987\ntime_step .25', (4, 6), (4,))):
        commands = ['potential nep.txt', setup]
        for n in steps:
            interval = 1 if name == 'adaptive' else n
            commands += ['ensemble nve', 'dump_thermo 1', f'dump_restart {n}',
                         f'dump_xyz {interval} {STATE} {PROPERTIES}', f'run {n}']
        files = {'model.xyz': model, 'nep.txt': potential, 'run.in': '\n'.join(commands) + '\n'}
        yield Case(name, 'integrators', files, partitions=counts, minimum=1,
                   verify=verify_adaptive if name == 'adaptive' else None)


def verify_qtb_migration(path, p):
    initial, = frames(path / 'model.xyz')
    half_box = lattice(initial)[0] * .5
    previous = initial['data']['pos'][::3]
    crossings = []
    for frame in frames(path / STATE):
        current = frame['data']['pos'][::3]
        crossings.append(sum(abs(x - y) > half_box for x, y in zip(current, previous)))
        previous = current
    exact(crossings == [2, 2, 2, 0, 0, 0, 0, 0], f'{path} QTB migration steps {crossings}')
    exact(any(frame['data']['vel'][1::3]), f'{path} QTB noise missing')


def verify_ttm_migration(path, p):
    verify_ttm(path, p)
    initial, = frames(path / 'model.xyz')
    state, = frames(path / STATE)
    metal, = frames(path / 'metal.xyz')
    before = initial['data']['pos'][::3]
    after = state['data']['pos'][::3]
    half_box = lattice(initial)[0] * .5
    exact(sum(abs(x - y) > half_box for x, y in zip(before, after)) == 6, f'{path} missing TTM crossings')
    ids = [i for i, g in enumerate(initial['data']['group'][1::2]) if g == 1]
    for key, (_, width) in state['schema'].items():
        exact(list(metal['data'][key]) == select(state['data'][key], ids, width), f'{path} metal {key}')


def verify_ttm_double_migration(path, p):
    verify_ttm(path, p)
    nve, *steps = frames(path / STATE)
    exact(len(steps) == 6, f'{path} incorrect TTM trajectory length')
    old, new = lattice(nve)[0], lattice(steps[0])[0]
    before, after = nve['data']['pos'][0] / old, steps[0]['data']['pos'][0] / new
    old_bins, new_bins = math.floor(old / 2.75), math.floor(new / 2.75)
    bins = [math.floor(before * old_bins), math.floor(before * new_bins), math.floor(after * new_bins)]
    exact(bins == [10, 7, 8], f'{path} unexpected TTM migration bins {bins}')


def qtb_ttm(potential):
    model = silicon(nx=44, crossing=True)
    groups = additional_groups(model, metal=True)
    metal = '1 1 .001 1 .01 .5 .1 1 4 2 2 350 ttm_source .0001'
    for e in ('nvt_qtb 300 310 100 N_f 8 f_max 1800',
              'npt_qtb iso 0 0 temp 300 310 tperiod 100 pperiod 1000 N_f 8 f_max 1800',
              'ttm ' + metal + ' ttm_active_y 1', 'heat_ttm 300 100 10 0 1 ' + metal):
        name = e.split()[0]
        ttm = name.endswith('ttm')
        commands = ['potential nep.txt', 'time_step .125', 'ensemble ' + e,
                    f'dump_xyz 6 {STATE} {DUMP}', 'run 6']
        files = {'model.xyz': groups if ttm else model, 'nep.txt': potential,
                 'run.in': '\n'.join(commands) + '\n'}
        yield Case(name, 'integrators', files, (STATE, TTM) if ttm else (STATE,), ALL, minimum=1,
                   verify=verify_ttm if ttm else None, limits={TTM: (2e-6, 1e-8)} if ttm else {})

    atoms = []
    for direction in (-1, 1):
        for i in range(3):
            x = (-direction * (.35 + .7 * i)) % 220.8
            atoms.append(f'Si {x} {4 + 10 * i} {15 + 7 * direction} 28.085 {.7 * direction} 0 0')
    header = ('pbc="T T T" Lattice="220.8 0 0 0 30 0 0 0 30" '
              'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3')
    commands = ['potential lj.txt', 'time_step 1', 'ensemble nvt_qtb 300 310 100 N_f 8 f_max 120',
                f'dump_xyz 1 {STATE} {DUMP}', 'run 8']
    files = {'model.xyz': '\n'.join([str(len(atoms)), header, *atoms, '']),
             'lj.txt': LJ, 'run.in': '\n'.join(commands) + '\n'}
    yield Case('migration_qtb', 'integrators', files, (STATE,), (2, 3, 8), minimum=1,
               verify=verify_qtb_migration)

    groups = [f'{row} {i % 3} {int(i % 3 == 2)}' for i, row in enumerate(atoms)]
    groups.extend(f'Si {x} 15 15 28.085 0 0 0 2 0' for x in range(10, 211, 10))
    commands = ['potential lj.txt', 'time_step 1', 'ensemble heat_ttm 300 100 10 0 1 ' + metal,
                f'dump_xyz 6 metal.xyz group 1 1 {DUMP}', f'dump_xyz 6 {STATE} {DUMP}', 'run 6']
    files = {'model.xyz': '\n'.join([str(len(groups)), header + ':group:I:2', *groups, '']),
             'lj.txt': LJ, 'run.in': '\n'.join(commands) + '\n'}
    yield Case('migration_heat_ttm', 'integrators', files, (STATE, 'metal.xyz', TTM), (2, 3, 8),
               verify=verify_ttm_migration, limits={TTM: (2e-6, 1e-8)})

    model = ('4\npbc="T T T" Lattice="60 0 0 0 20 0 0 0 20" '
             'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\n'
             'Si 29.4 8 8 28.085 .7 0 0 1 1\n'
             'Si 10 8 8 28.085 0 0 0 1 1\n'
             'Si 46 8 8 28.085 0 0 0 1 1\n'
             'Si 54 8 8 28.085 0 0 0 0 0\n')
    dump = f'dump_xyz 1 {STATE} {DUMP}'
    commands = ['potential lj.txt', 'time_step .001', 'ensemble nve', dump, 'run 1',
                'change_box -14 0 0', 'time_step 1', 'ensemble ttm ' + metal, dump, 'run 6']
    files = {'model.xyz': model, 'lj.txt': LJ, 'run.in': '\n'.join(commands) + '\n'}
    yield Case('migration_ttm', 'integrators', files, (STATE, TTM), (2,), maximum=2,
               verify=verify_ttm_double_migration, limits={TTM: (2e-6, 1e-8)})


def close(value, target, label, atol=1e-12, rtol=2e-6):
    exact(abs(value - target) <= atol + rtol * abs(target), f'{label}: {value} != {target}')


def verify_springs(path, data, automatic):
    initial, = frames(path / 'model.xyz')
    lengths = lattice(initial)[::4]
    origin = initial['data']['pos']
    msd, energy = [], []
    for frame in frames(path / STATE):
        delta = [math.remainder(a - b, lengths[i % 3])
                 for i, (a, b) in enumerate(zip(frame['data']['pos'], origin))]
        msd.append(math.fsum(d * d for d in delta) / initial['n'])
        energy.append(math.fsum(frame['data']['potential']) / initial['n'])
    exact(len(msd) == 10 and msd[0] > 0, f'{path} missing spring trajectory')
    spring = 3 * 8.617343e-5 * 300 / (.5 * (msd[0] + msd[1])) if automatic else 6
    indices = range(10) if len(data) == 10 else (2, 3, 4, 5, 7, 8, 9)
    for row, i in zip(data, indices):
        close(row[-2], energy[i], f'{path} PE at step {i + 1}')
        close(row[-1], .5 * spring * msd[i], f'{path} spring energy at step {i + 1}')
    if len(data) == 10:
        return
    weight = 210 * (2 / 9) ** 4
    derivative = (0, weight, weight, 0, 0, -weight, -weight)
    for row, d in zip(data, derivative):
        close(row[1], d, f'{path} switching rate', atol=1e-10)
    return .5 * math.fsum(abs(d) * (energy[i] - .5 * spring * msd[i])
                          for d, i in zip(derivative, indices))


def verify_rs(path):
    schedule = (1, 1, 1, .75, .6, .5, .5, .5, .5, .6, .75, 1)
    states = list(frames(path / STATE))
    exact(len(states) == len(schedule), f'{path} missing TI RS trajectory')
    for step, (frame, scale) in enumerate(zip(states, schedule), 1):
        data = frame['data']
        for atom in range(0, frame['n'], 2):
            pos = data['pos']
            bond = [pos[i + 3] - pos[i] for i in range(3 * atom, 3 * atom + 3)]
            r2 = sum(v * v for v in bond)
            exact(0 < r2 < 4.5 ** 2, f'{path} invalid dimer at step {step}')
            sr6 = (2.1 ** 2 / r2) ** 3
            force = [scale * 2.4 * sr6 * (1 - 2 * sr6) * v / r2 for v in bond]
            for i, sign in ((atom, 1), (atom + 1, -1)):
                for d in range(3):
                    close(data['force'][3 * i + d], sign * force[d],
                          f'{path} atom {i} force at step {step}', 1e-8, 4e-5)
                    for j in range(3):
                        virial = -.5 * bond[d] * force[j]
                        exact(abs(virial) > 1e-6, f'{path} degenerate virial')
                        close(data['virial'][9 * i + 3 * d + j], virial,
                              f'{path} atom {i} virial at step {step}', 1e-8, 4e-5)


def verify_ti(path, p, kind, automatic, dimers):
    filename = path / (kind + '.csv')
    with filename.open() as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        data = [numbers(fields, str(filename)) for fields in reader]
    shape = {'ti': (10, 2), 'ti_as': (6, 2), 'ti_rs': (8 if dimers else 6, 3)}
    size, width = shape.get(kind, (5 if automatic and not dimers else 7, 4))
    exact(len(data) == size and len(header) == width and all(len(r) == width for r in data),
          f'{path} incorrect {kind} history')
    if kind == 'ti_as':
        for row, pressure in zip(data, (0, .05, .1, .1, .05, 0)):
            close(row[0], pressure / 160.2177, f'{path} pressure')
            exact(row[1] > 0, f'{path} nonpositive volume')
        return
    if kind == 'ti_rs':
        ratios = (1, .75, .6, .5) if dimers else (1, 300 / 315, 300 / 330)
        for row, ratio in zip(data, ratios + ratios[::-1]):
            close(row[0], ratio, f'{path} temperature ratio')
        if dimers:
            verify_rs(path)
        return
    if kind == 'ti_nep':
        exact(max(abs(r[2] - r[3]) for r in data) > 1e-4, f'{path} missing second model')
    else:
        exact(all(r[-1] > 0 for r in data), f'{path} missing reference energy')
    if dimers:
        integral = verify_springs(path, data, automatic)
    if kind == 'ti':
        return
    exact(data[0][0] == 0 and max(r[0] for r in data) == 1 and
          min(r[1] for r in data) < 0 < max(r[1] for r in data), f'{path} missing switching legs')
    if not dimers:
        integral = .5 * math.fsum(abs(r[1]) * (r[2] - r[3]) for r in data)
    fields = dict(line.split(':', 1) for line in (path / (kind + '.yaml')).read_text().splitlines())
    key = {'ti_nep': 'F_diff', 'ti_liquid': 'ES_diff', 'ti_spring': 'E_diff'}[kind]
    close(float(fields[key]), integral, f'{path} {key}', 6e-7 if dimers else 2e-6,
          0 if dimers else 2e-6)


def ti_case(name, kind, args, model, potentials, dimers=False):
    steps = 12 if kind == 'ti_rs' and dimers else 10
    potential = 'lj.txt' if dimers else 'nep.txt'
    commands = [f'potential {potential}', 'time_step .125', f'ensemble {kind} {args}',
                f'dump_xyz {1 if dimers else steps} {STATE} {DUMP}', f'run {steps}']
    files = {'model.xyz': model, 'run.in': '\n'.join(commands) + '\n', **potentials}
    outputs = (STATE, kind + '.csv')
    if kind in ('ti_spring', 'ti_liquid', 'ti_nep'):
        outputs += (kind + '.yaml',)
    verify = partial(verify_ti, kind=kind, automatic=name.endswith('_auto'), dimers=dimers)
    return Case(name, 'ti', files, outputs, (2, 3) if dimers else ALL, verify=verify, minimum=1,
                kind='fallback' if kind in ('ti_liquid', 'ti_nep') else 'distributed',
                reason=f'ensemble {kind}.' if kind in ('ti_liquid', 'ti_nep') else '',
                limits={f: (3e-5, 3e-4) for f in outputs[1:]}, quick=name == 'dimer_ti_auto')


def ti_cases(potential):
    model = silicon(nx=48, crossing=True)
    original = potential.read_text()
    larger = original.replace('cutoff 5 5 53 53', 'cutoff 5.7 5.7 96 96')
    exact(larger != original, 'Auxiliary potential needs a different cutoff')
    for name, args in (
            ('ti', 'lambda .4 temp 300 spring Si 6'),
            ('ti_spring', 'temp 300 tswitch 3 tequil 2 spring Si 6'),
            ('ti_spring_auto', 'temp 300 tswitch 2 tequil 3'),
            ('ti_as', 'temp 300 iso 0 .1 tperiod 100 pperiod 1000 tswitch 3 tequil 2'),
            ('ti_rs', 'temp 300 330 iso .1 tperiod 100 pperiod 1000 tswitch 3 tequil 2'),
            ('ti_liquid', 'temp 300 sigmasqrd 2.25 p 25 tswitch 3 tequil 2'),
            ('ti_nep', 'temp 300 nep2 second.txt tswitch 3 tequil 2')):
        files = {'nep.txt': potential}
        if name == 'ti_nep':
            files['nep.txt'], files['second.txt'] = larger, original
        yield ti_case(name, name.replace('_auto', ''), args, model, files)
        if name == 'ti_liquid':
            for suffix, sigma, radius in (('local', '1', '4'), ('wide', '2.25', '6')):
                case = ti_case('ti_liquid_' + suffix, name, args.replace('2.25', sigma), model, files)
                case.files['run.in'] = case.files['run.in'].replace('run 10', f'compute_rdf {radius} 41 2\nrun 10')
                case.outputs += ('rdf.out',)
                case.partitions = (2, 3)
                yield case


def verify_sd(path, p):
    frame, = frames(path / STATE)
    pos = frame['data']['pos']
    close(pos[3] - pos[0], 2.4, f'{path} SD trial decision', 1e-8, 0)


def verify_outer_ti(path, p):
    verify_ti(path, p, 'ti_liquid', False, False)
    states = list(frames(path / STATE))
    exact(len(states) == 10, f'{path} missing liquid TI frames')
    scale = 25 * 300 * 8.6173e-5
    with (path / 'ti_liquid.csv').open() as stream:
        rows = list(csv.reader(stream))[1:]
    for row, step in zip(rows, (2, 3, 4, 5, 7, 8, 9)):
        data = states[step]['data']
        dx = data['pos'][3] - data['pos'][0] - 220.8
        exact(10 < abs(dx) < 11, f'{path} unexpected periodic separation')
        q = 1 / math.expm1(dx * dx / 9)
        close(float(row[3]), .5 * scale * math.log1p(q), f'{path} UF energy', 1e-12, 3e-6)
        fx = -2 * scale * dx * q * float(row[0]) / 9
        close(data['force'][0], fx, f'{path} UF force', 1e-11, 3e-6)
        close(data['force'][3], -fx, f'{path} reverse UF force', 1e-11, 3e-6)


def dimer_cases():
    header = ('pbc="T T T" Lattice="220.8 0 0 0 30 0 0 0 30" '
              'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3')
    model = f'2\n{header}\nSi 109.1 8 8 28.085 0 0 0\nSi 111.7 8 8 28.085 0 0 0\n'
    outer = f'2\n{header}\nSi 0.4 8 8 28.085 0 0 0\nSi 210.8 8 8 28.085 0 0 0\n'
    commands = ['potential lj.txt', 'time_step 1e-8', 'ensemble nve', 'run 2',
                'ensemble ti_liquid temp 300 sigmasqrd 9 p 25 tswitch 3 tequil 2',
                f'dump_xyz 1 {STATE} {DUMP}', 'run 10', 'ensemble nve', 'run 2']
    files = {'lj.txt': LJ, 'model.xyz': outer, 'run.in': '\n'.join(commands) + '\n'}
    yield Case('ti_liquid_outer', 'ti', files, (STATE, 'ti_liquid.csv', 'ti_liquid.yaml'),
               (2, 3), verify=verify_outer_ti, kind='fallback', reason='ensemble ti_liquid.')
    for steps in (1, 2):
        commands = ['potential lj.txt', f'minimize sd 1e-10 {steps}', 'time_step 1e-20',
                    'ensemble nve', f'dump_xyz 1 {STATE} {DUMP}', 'run 1']
        files = {'lj.txt': LJ, 'model.xyz': model, 'run.in': '\n'.join(commands) + '\n'}
        yield Case(f'sd_trial_{steps}', 'integrators', files, (STATE,), (2,), verify=verify_sd, minimum=1)
    rng = random.Random(433)
    atoms = []
    for i, x in enumerate((110.398125, 110.401875, 53, 78, 135, 160)):
        y = 20 if i == 1 else 7
        offset = 2.45 + .035 * i
        for j in (0, 1):
            v = [rng.uniform(-.003, .003) for d in range(3)]
            if (i, j) == (0, 0):
                v[0] = .01
            if (i, j) == (1, 1):
                v[0] = -.01
            dx = -j * offset if i == 0 else (1 - j) * offset if i == 1 else j * offset
            row = ('Si', x + dx, y + j * (.72 + .03 * i), 8 + j * .8, 26 + i, *v)
            atoms.append(' '.join(map(str, row)))
    model = '\n'.join([str(len(atoms)), header, *atoms, ''])
    for name, kind, args in (
            ('fixed', 'ti', 'lambda .4 spring Si 6'),
            ('explicit', 'ti_spring', 'tswitch 3 tequil 2 spring Si 6'),
            ('auto', 'ti_spring', 'tswitch 3 tequil 2'),
            ('rs', 'ti_rs', 'temp 300 600 tperiod 100 iso 0 pperiod 1000 tequil 2 tswitch 4')):
        if kind != 'ti_rs':
            args = 'temp 300 ' + args
        yield ti_case('dimer_ti_' + name, kind, args, model, {'lj.txt': LJ}, dimers=True)


def cases(repo, p):
    potential = repo / 'potentials/nep/Si_2022_NEP4_3body.txt'
    yield from integrators(potential)
    yield from qtb_ttm(potential)
    yield from ti_cases(potential)
    yield from dimer_cases()
