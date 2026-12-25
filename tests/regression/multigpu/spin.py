from functools import partial
import math
import re

from cases import ALL
from checks import RESTART_SCHEMA, SCHEMA, check_crossings, check_trajectory, exact, frames, lattice, metric
from specs import Case, PROPERTIES
from systems import interfaces


VECTOR = ('R', 3)
FIELD = ('add_mfield 0 1 11 -23 37', 'add_mfield region 0 .45 0 1 0 1 -31 19 41')


def restart_fields(tspin):
    schema = dict(RESTART_SCHEMA, spin=VECTOR)
    if tspin:
        schema['spin_vel'] = VECTOR
    return schema


def verify_spin(method, axis, crossing, frozen, cap, path, p):
    schema = dict(SCHEMA, spin=VECTOR, mforce=VECTOR)
    if method == 'tspin':
        schema['spin_vel'] = VECTOR
    initial, states = check_trajectory(path, schema, restart_fields(method == 'tspin'))
    start = initial['data']
    if crossing:
        check_crossings(initial, states[-1], p, axis)
    if method == 'glsd':
        text = (path / 'run.log').read_text()
        counts = re.findall(r'GLSD midpoint steps accepted at iteration cap before convergence: (\d+) of (\d+)\.', text)
        exact(len(counts) == 1 and int(counts[0][1]) == len(states), f'{path}: wrong GLSD step count')
        if cap:
            exact(int(counts[0][0]) == len(states), f'{path}: GLSD cap not reached')
    evolved = False
    for frame in states:
        data = frame['data']
        if frozen:
            exact(not metric(data['pos'], start['pos'], 1e-12)['exceedances'], f'{path}: lattice moved')
        exact(max(map(abs, data['mforce'])) > 1e-9, f'{path}: missing magnetic forces')
        for i, element in enumerate(start['species']):
            idx = slice(3 * i, 3 * i + 3)
            a, b = start['spin'][idx], data['spin'][idx]
            if element == 'Ge':
                exact(not any(b), f'{path}: nonzero inactive spin {i}')
                if 'spin_vel' in data:
                    exact(not any(data['spin_vel'][idx]), f'{path}: nonzero inactive spin velocity {i}')
            elif method == 'fixed':
                exact(a == b, f'{path}: fixed spin {i} changed')
            else:
                evolved |= math.dist(a, b) > 1e-13
                if method == 'sib':
                    exact(abs(math.hypot(*a) - math.hypot(*b)) < 1e-11, f'{path}: SIB changed spin length {i}')
    exact(method == 'fixed' or evolved, f'{path}: spins did not evolve')


def check_field(path, control):
    scale = 5.7883818060e-5
    seen = set()
    for current, base in zip(frames(path / 'state.xyz'), frames(control / 'state.xyz')):
        data, plain = current['data'], base['data']
        length = lattice(current)[0]
        for i, element in enumerate(data['species']):
            in_group = data['group'][i] == 1 and element == 'Fe'
            in_region = 0 <= data['pos'][3 * i] / length < .45 and element == 'Fe'
            seen.add((in_group, in_region))
            b = [scale * (x * in_group + y * in_region) for x, y in zip((11, -23, 37), (-31, 19, 41))]
            delta = [data['mforce'][3 * i + d] - plain['mforce'][3 * i + d] for d in range(3)]
            energy = -sum(b[d] * data['spin'][3 * i + d] for d in range(3))
            exact(math.dist(delta, b) < 1e-7, f'{path}: magnetic force on atom {i}')
            exact(abs(data['potential'][i] - plain['potential'][i] - energy) < 1e-7,
                  f'{path}: Zeeman energy on atom {i}')
    exact(len(seen) == 4, f'{path}: incomplete field coverage')


def fire_exchange(p, zero=False):
    length = 35 * p + .5
    schema = 'species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1:spin:R:3:spin_vel:R:3'
    rows = []
    for k in range(p):
        for side in (-1, 1):
            edge = k * length / p + side * 1e-7
            for dx, dy, dz, spin in ((0, 0, 0, f'{.4 + .1 * k} -.3 .7'),
                                     (2.1, .2, .5, '.8 -.4 1.1'), (-2.4, .9, .4, '0 0 0')):
                x = (edge + dx) % length
                y = 10 + 5 * side + dy
                if zero:
                    spin = '0 0 0'
                rows.append(f'Fe {x} {y} {8 + dz} {55 + .01 * len(rows)} .001 .002 -.003 '
                            f'{k % 2} {spin} .002 -.003 .004')
    return (f'{len(rows)}\npbc="T T T" Lattice="{length} 0 0 0 20 0 0 0 20" Properties={schema}\n'
            + '\n'.join(rows) + '\n')


def fire_spin_step(spin, field, variable):
    radius = math.hypot(*spin)
    if not radius:
        scale = .01 if variable else 0
        if any(field):
            scale = min(scale, .1 / math.hypot(*field))
        return [scale * b for b in field]
    unit = [x / radius for x in spin]
    radial = sum(x * b for x, b in zip(unit, field))
    tangent = [b - radial * x for x, b in zip(unit, field)]
    norm = math.hypot(*tangent)
    theta = min(.1, .01 * norm * (radius if variable else 1 / radius))
    if variable:
        radius += max(-.1, min(.1, .01 * radial))
    scale = math.sin(theta) / norm if norm else 0
    return [radius * (math.cos(theta) * x + scale * y) for x, y in zip(unit, tangent)]


def check_fire_cell(before, after, hydrostatic):
    h = lattice(before)
    w = [math.fsum(before['data']['virial'][i::9]) for i in range(9)]
    if hydrostatic:
        mean = (w[0] + w[4] + w[8]) / 3
        w = [mean if i % 4 == 0 else 0 for i in range(9)]
    factor = .01 / (h[0] * h[4] * h[8]) ** (2 / 3)
    scale = min(factor, .01 / math.hypot(*w)) if any(w) else 0
    expected = [h[3 * j + i] + scale * sum(w[3 * k + i] * h[3 * j + k] for k in range(3))
                for j in range(3) for i in range(3)]
    exact(not metric(lattice(after), expected, 1e-8)['exceedances'], 'Incorrect Spin FIRE cell update')
    r = before['data']['unwrapped_position']
    f = before['data']['force']
    expected = []
    for j in range(0, len(r), 3):
        kick = min(.01, .1 / math.hypot(*f[j:j + 3])) if any(f[j:j + 3]) else 0
        for i in range(3):
            affine = scale * sum(w[3 * k + i] * r[j + k] for k in range(3))
            expected.append(r[j + i] + kick * f[j + i] + affine)
    exact(not metric(after['data']['unwrapped_position'], expected, 1e-8)['exceedances'],
          'Incorrect Spin FIRE position update')


def verify_fire(mode, variable, path, p):
    schema = dict(SCHEMA, spin=VECTOR, mforce=VECTOR, spin_vel=VECTOR)
    initial, states = check_trajectory(path, schema, restart_fields(True))
    start, end = states[0]['data'], states[-1]['data']
    log = (path / 'run.log').read_text()
    status = re.findall(r'Spin FIRE finished: (\w+); steps (\d+);', log)
    for key in ('vel', 'spin_vel'):
        exact(start[key] == end[key], f'{path}: FIRE changed physical {key}')
    if mode == 'zero':
        exact(status == [('converged', '0')] * 2 and not any(end['spin']), f'{path}: zero moments')
        return
    count = 1 if mode in ('cell', 'hydrostatic') else 5
    exact(status == [('maximum_steps', str(count))], f'{path}: unexpected FIRE termination {status}')
    exact(start['spin'] != end['spin'], f'{path}: no spin update')
    for i, element in enumerate(start['species']):
        idx = slice(3 * i, 3 * i + 3)
        a, b = start['spin'][idx], end['spin'][idx]
        if element == 'Ge':
            exact(not any(b), f'{path}: inactive moment changed')
        elif not variable:
            exact(abs(math.hypot(*a) - math.hypot(*b)) < 1e-11, f'{path}: spin length {i}')
        if count == 1 and element == 'Fe':
            expected = fire_spin_step(a, start['mforce'][idx], variable)
            exact(math.dist(b, expected) < 1e-8, f'{path}: incorrect spin update {i}')
    if mode == 'spin':
        exact(not metric(start['unwrapped_position'], end['unwrapped_position'], 1e-12)['exceedances'],
              f'{path}: lattice moved')
    if mode == 'atoms':
        length = lattice(initial)[0]
        pairs = list(zip(start['pos'][::3], end['unwrapped_position'][::3]))
        for k in range(1, p + 1):
            edge = k * length / p
            exact(any((x - edge) * (y - edge) < 0 for x, y in pairs) or
                  (k == p and any(y < 0 for x, y in pairs)), f'{path}: no migration at {edge}')
    if mode in ('cell', 'hydrostatic'):
        check_fire_cell(states[0], states[-1], mode == 'hydrostatic')
    else:
        exact(lattice(initial) == lattice(states[-1]), f'{path}: cell changed')


def fire_cases(model, p):
    dump = ['ensemble nve', 'dump_thermo 1', 'dump_restart 1',
            f'dump_xyz 1 state.xyz {PROPERTIES} spin mforce spin_velocity', 'run 1']
    for variable in (0, 1):
        kind = 'variable' if variable else 'fixed'
        for mode, flags in (('spin', ''), ('atoms', ' 0'), ('cell', ' 0 1'), ('hydrostatic', ' 0 1 1')):
            axis = 'x' if mode == 'atoms' else 'y'
            cell = mode in ('cell', 'hydrostatic')
            model_xyz = fire_exchange(p) if mode == 'atoms' else interfaces(
                p, axis, spin=True, spin_velocity=True, empty=mode == 'spin' and variable, skew=cell)
            minimize = f'minimize spin_fire 1e-14 {1 if cell else 5} {variable}{flags}'
            commands = [f'potential nep.txt {axis}', 'time_step 0', *dump, minimize, *dump]
            files = {'model.xyz': model_xyz, 'nep.txt': model, 'run.in': '\n'.join(commands) + '\n'}
            yield Case(f'spin_fire_{kind}_{mode}', 'spin', files, axis=axis,
                       partitions=ALL if mode == 'atoms' else (2, 3, 8),
                       quick=(kind, mode) in (('fixed', 'atoms'), ('variable', 'cell')),
                       verify=partial(verify_fire, mode, variable))
    commands = ['potential nep.txt x', 'time_step 0', *dump, 'minimize spin_fire 1e-7 10 0',
                'minimize spin_fire 1e-7 10 0', *dump]
    files = {'model.xyz': fire_exchange(p, True), 'nep.txt': model, 'run.in': '\n'.join(commands) + '\n'}
    yield Case('spin_fire_zero', 'spin', files, partitions=(2, 3), verify=partial(verify_fire, 'zero', 0))


def cases(repo, p):
    p = max(p, 2)
    model = repo / 'tests/pytest/fixtures/nep_spin/c3l2s2_fege.nep'

    def spin(name, ensemble, method, axis='x', actions=(), counts=(3,), steps=3, quick=False,
             crossing=False, frozen=False, empty=False, split=False, resume=False, cap=False,
             repeat=False, spec=None, velocity=False, fire=False):
        fields = PROPERTIES + ' spin mforce' + (' spin_velocity' if method == 'tspin' else '')
        xyz = interfaces(p, axis, empty=empty, spin=True, spin_velocity=velocity, seeded=fire)
        setup = [f'potential nep.txt {axis}', 'time_step .05']
        if fire:
            setup += ['change_box .2 -.1 .1', 'minimize spin_fire 1e-12 4 1 0', 'velocity 300 seed 5524']

        def segment(n):
            return ['ensemble ' + ensemble, *actions, 'dump_thermo 1', f'dump_restart {n}',
                    f'dump_xyz 1 state.xyz {fields}', f'run {n}']

        commands = setup + segment(steps)
        if resume:
            commands += segment(steps)
        if split:
            half = steps // 2
            prefix = setup + segment(half)
            prefix[-2] = f'dump_xyz {half} state.xyz {fields}'
            spec = dict(split='\n'.join(prefix) + '\n', restart_schema=restart_fields(True))
        files = {'model.xyz': xyz, 'nep.txt': model, 'run.in': '\n'.join(commands) + '\n'}
        return Case('spin_' + name, 'spin', files, partitions=counts, axis=axis, quick=quick,
                    verify=partial(verify_spin, method, axis, crossing, frozen, cap),
                    repeat=repeat, spec=spec or {})

    yield from fire_cases(model, p)
    yield spin('fire_tspin', 'nve_tspin mass_factor 1.5', 'tspin', counts=(2, 3, 8), fire=True, velocity=True)
    zbl = spin('zbl', 'nve', 'fixed', counts=(2, 3))
    zbl.files['nep.txt'] = model.read_text().replace('model nep_spin\n', 'model nep_spin\nzbl 1 5\n')
    yield zbl
    yield spin('fixed', 'nve', 'fixed', counts=(2, 3), crossing=True)
    yield spin('field', 'nve', 'fixed', actions=FIELD, counts=(2, 3),
               spec={'control': 'spin_fixed', 'compare_control': check_field})
    yield spin('fixed_nhc', 'nvt_nhc 300 315 100', 'fixed', axis='z')
    for method, options, mode in (
            ('tspin', 'mass_factor Fe 1.5 Ge 0 seed 2468', 'iso'),
            ('sib', 'alpha .08 seed 8817', 'aniso'),
            ('glsd', 'damping .05 seed 4721', 'tri')):
        nve = 'mass_factor 1.5' if method == 'tspin' else 'lattice on'
        if method == 'glsd':
            nve += ' damping 0'
        yield spin('nve_' + method, f'nve_{method} {nve}', method, actions=FIELD,
                   counts=ALL, crossing=True, quick=True, velocity=method == 'tspin')
        yield spin('nvt_' + method, f'nvt_{method} 300 330 50 lattice off {options}', method,
                   axis='z', actions=FIELD, frozen=True, counts=(2, 3, 8))
        yield spin('nvt_lan_' + method, f'nvt_lan_{method} 300 330 50 {options}', method,
                   axis='y', actions=FIELD + ('add_random_force .003',), counts=(2, 3, 8),
                   repeat=True, quick=method == 'glsd')
        yield spin('npt_' + method, f'npt_{method} temp 300 300 {mode} 0 0 tperiod 100 pperiod 5000 {options}',
                   method, axis='x', counts=(2, 3), actions=FIELD)
    yield spin('empty', 'nvt_sib 300 300 100 lattice on alpha .02 seed 741', 'sib',
               empty=True, counts=(2, 3, 8), actions=FIELD)
    yield spin('cap', 'nvt_glsd 300 300 40 damping .05 seed 883 midpoint_tol 1e-15 midpoint_max_iter 1',
               'glsd', cap=True, actions=FIELD)
    yield spin('continuation', 'nvt_tspin 300 300 100 seed 710', 'tspin', resume=True)
    yield spin('restart', 'nve_tspin mass_factor 1.5', 'tspin', steps=4, counts=(2, 3, 8),
               velocity=True, split=True, crossing=True)
