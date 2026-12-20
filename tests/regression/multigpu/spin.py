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


def cases(repo, p):
    p = max(p, 2)
    model = repo / 'tests/pytest/fixtures/nep_spin/c3l2s2_fege.nep'

    def spin(name, ensemble, method, axis='x', actions=(), counts=(3,), steps=3, quick=False,
             crossing=False, frozen=False, empty=False, split=False, resume=False, cap=False,
             repeat=False, spec=None, velocity=False):
        fields = PROPERTIES + ' spin mforce' + (' spin_velocity' if method == 'tspin' else '')
        xyz = interfaces(p, axis, empty=empty, spin=True, spin_velocity=velocity)
        setup = [f'potential nep.txt {axis}', 'time_step .05']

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
