from functools import partial
import math

from cases import segment
from checks import exact, frames, lattice, numbers
from specs import Case, PROPERTIES


ALL = tuple(range(2, 9))
CELL = 3.0
MIN_CELLS = 'Each GPU partition must have at least 8 cells.'


def model(box, atoms, pbc='T T T'):
    x, y, z = box
    schema = 'species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1'
    rows = [str(len(atoms)), f'pbc="{pbc}" Lattice="{x} 0 0 0 {y} 0 0 0 {z}" Properties={schema}']
    for i, (x, y, z, vx, vy, vz) in enumerate(atoms):
        rows.append(f'Si {x} {y} {z} {26 + i * .125} {vx} {vy} {vz} {i % 2}')
    return '\n'.join(rows) + '\n'


def exchange(p):
    bins = 8 * p + 1
    length = CELL * bins + .25
    atoms = []
    for i in range(p):
        edge = (i * bins // p) * length / bins
        atoms.append(((edge - .006) % length, 5, 8, .016, 0, 0))
        atoms.append((edge + .006, 7.6, 8, -.016, 0, 0))
    return model((length, 20, 20), atoms)


def refill(p):
    length = CELL * 8 * p + .25
    edge = length / p
    atoms = [(4, edge - .006, 8, 0, 0, 0), (6.6, edge - .006, 8, 0, .016, 0),
             (13, edge - .010, 8, 0, .016, 0), (15.6, edge - .010, 8, 0, 0, 0),
             (9, 10.4, 8, 0, 0, 0)]
    return model((length + 18, length, 20), atoms, 'T T F')


def check_cmass(path, states):
    rows = [numbers(line.split(), 'cmass.out') for line in (path / 'cmass.out').read_text().splitlines()
            if line.strip() and not line.startswith('#')]
    exact(len(rows) == len(states), 'Wrong number of group center-of-mass samples')
    for step, (row, frame) in enumerate(zip(rows, states), 1):
        data = frame['data']
        ids = [i for i, group in enumerate(data['group']) if group == 1]
        mass = data['mass']
        position = data['unwrapped_position']
        total = sum(mass[i] for i in ids)
        exact(len(row) == 4 and abs(row[0] - step * .00025) < 1e-10, f'cmass time at step {step}')
        for d in range(3):
            center = sum(mass[i] * position[3 * i + d] for i in ids) / total
            exact(abs(center - row[d + 1]) < 1e-7, f'Group center at step {step}, component {d}')


def verify_migration(axis, path, p):
    initial = next(frames(path / 'model.xyz'))
    states = list(frames(path / 'state.xyz'))
    exact(len(states) == 4, 'Expected four migration frames')
    length = lattice(initial)[4 * axis]
    bins = math.floor(length / CELL)
    exact(bins == 8 * p + (axis == 0), 'Unexpected migration cell count')
    for step, frame in enumerate([initial] + states):
        data = frame['data']
        for i, x in enumerate(data['pos'][axis::3]):
            label = f'Migration at step {step}, atom {i}'
            exact(0 <= x < length, label + ': position outside box')
            cell = math.floor(x * bins / length)
            owner = ((cell + 1) * p - 1) // bins
            image = 0
            if axis == 0:
                edge, side = divmod(i, 2)
                if step >= 2:
                    side = 1 - side
                    if edge == 0:
                        image = 2 * side - 1
                expected = (edge + side - 1) % p
            else:
                expected = int((i == 1 and step >= 2) or (i == 2 and step >= 3))
            exact(owner == expected, f'{label}: slab {owner}, expected {expected}')
            if step:
                u = data['unwrapped_position'][3 * i + axis]
                exact(abs(u - x - image * length) < 1e-8, f'{label}: expected image {image}')
    check_cmass(path, states)


def halo(p, periodic_x):
    length = CELL * 8 * p + .25
    x = 5 if periodic_x else -1.25
    atoms = []
    for edge, start in ((length / p, 4), (0, 20)):
        for y, outer in ((start, 6.2), (start + 8, 9)):
            for dx, dz in ((0, -.2), (.5, 2.8), (0, outer)):
                atoms.append((x + dx, y, (edge + dz) % length, .0002, 0, 0))
    if not periodic_x:
        atoms.append((21.25, 4, length / p + .2, .0002, 0, 0))
    return model((20, 36, length), atoms, 'T T T' if periodic_x else 'F T T')


def verify_halo(periodic_x, path, p):
    frame = next(frames(path / 'state.xyz'))
    length = lattice(frame)[8]
    data = frame['data']
    z = data['pos'][2::3]
    force = data['force'][2::3]
    energy = data['potential']
    for i, edge in ((0, length / p), (6, 0)):
        for j in (i, i + 3):
            dz = [(x - edge + .5 * length) % length - .5 * length for x in z[j:j + 3]]
            cells = [math.floor(x * (8 * p) / length) for x in dz]
            exact(cells[:2] == [-1, 0] and 2 <= cells[2] <= 3, 'Unexpected halo layers')
            separation = dz[2] - dz[1]
            exact(dz[2] - dz[0] > 5 and (separation < 4 if j == i else separation > 5),
                  'Unexpected indirect neighbor geometry')
        exact(abs(energy[i] - energy[i + 3]) < 5e-5, 'Outer atom changed direct site energy')
        exact(abs(force[i] - force[i + 3]) > .01, 'Missing indirect NEP force across interface')
    for i in range(6):
        exact(abs(force[i] - force[i + 6]) < 5e-4, 'Internal and periodic halo forces differ')
    if not periodic_x:
        x = data['pos'][::3]
        exact(max(x[:-1]) < 0 and x[-1] > lattice(frame)[0], 'Wrapped atoms along open x')
        exact(max(map(abs, data['force'][-3:])) < 1e-8, 'Force leaked across open faces')


def verify_resize(path, p):
    states = list(frames(path / 'state.xyz'))
    exact(len(states) == 2, 'Expected one frame before and after the box change')
    for step, frame in enumerate(states):
        length = lattice(frame)[0]
        bins = 8 * p + 1 - step
        exact(abs(length - (CELL * bins + .25)) < 1e-8, 'Unexpected box length after resize')
        edge = 8 * length / bins
        first, second = frame['data']['pos'][::3]
        exact((first < edge) == bool(step) and edge < second, 'Missing slab change after resize')
        exact(2 < second - first < 3, 'Unexpected separation after resize')


def verify_sd_migration(path, p):
    before, after = frames(path / 'state.xyz')
    accepted = .1 + .12 + .144
    rejected = .1728
    displacement = accepted + rejected * .2
    for i, x in enumerate(before['data']['pos'][::3]):
        if i % 2 == 0:
            edge = lattice(before)[0] if i else lattice(before)[0] / p
            exact(x + displacement < edge < x + accepted + rejected, 'SD trial did not cross')
        expected = x + (displacement if i % 2 == 0 else -displacement)
        for field in ('pos', 'unwrapped_position'):
            actual = after['data'][field][3 * i]
            exact(abs(actual - expected) < 1e-6, f'{path} SD rollback atom {i} {field}')


def verify_sd_accepted_images(path, p):
    before, after = frames(path / 'state.xyz')
    length = lattice(before)[0]
    for frame, x in ((before, length - .05), (after, .05)):
        data = frame['data']
        for i, image in ((0, 0), (2, -1)):
            exact(abs(data['pos'][3 * i] - x) < 1e-6, f'{path} SD position atom {i}')
            u = data['unwrapped_position'][3 * i]
            exact(abs(u - x - image * length) < 1e-6, f'{path} SD image atom {i}')


def cases(repo, p):
    p = max(p, 2)
    potential = repo / 'potentials/nep/Si_2022_NEP4_3body.txt'
    rollback = [(x, 8, 8, 0, 0, 0) for x in (109.9, 113.15, 220.3, 2.75)]
    accepted = [(x, y, 8, 0, 0, 0) for y, start in ((8, 220.75), (18, -.05)) for x in (start, 3.2)]
    sample = f'ensemble nve\ndump_xyz 1 state.xyz {PROPERTIES}\nrun 1\n'
    for name, atoms, steps, verify in (
            ('sd_migration', rollback, 5, verify_sd_migration),
            ('sd_accepted_images', accepted, 1, verify_sd_accepted_images)):
        text = 'potential lj.txt\ntime_step 1e-20\n' + sample + f'minimize sd 1e-10 {steps}\n' + sample
        files = {'model.xyz': model((220.8, 30, 30), atoms), 'lj.txt': 'lj 1 Si\n.1 2.1 4.5\n',
                 'run.in': text}
        yield Case(name, 'geometry', files, ('state.xyz',), (2,), maximum=2, verify=verify)

    for name, axis, xyz, steps, verify in (
            ('geometry_exchange', 'x', exchange(p), (2, 2), partial(verify_migration, 0)),
            ('geometry_refill', 'y', refill(p), (4,), partial(verify_migration, 1)),
            ('geometry_halo', 'z', halo(p, True), (1,), partial(verify_halo, True)),
            ('geometry_open', 'z', halo(p, False), (1,), partial(verify_halo, False))):
        selected = axis != 'z'
        dt = .25 if selected else .001
        text = f'potential nep.txt\ntime_step {dt}\n'
        for count in steps:
            if selected:
                text += 'compute_cmass 1 group 0 1\n'
            text += segment(count, 1, selected=selected)
        outputs = ('state.xyz', 'restart.xyz', 'thermo.out')
        if selected:
            outputs += ('selected.xyz', 'cmass.out')
        spec = dict(kind='short', name=name, changing_box=False, selected=selected,
                    times=[dt * i for i in range(1, sum(steps) + 1)])
        files = {'model.xyz': xyz, 'nep.txt': potential, 'run.in': text}
        yield Case(name, 'geometry', files, outputs, ALL, axis, quick=name != 'geometry_open',
                   spec=spec, verify=verify, repeat=name == 'geometry_exchange')

    length = CELL * 8 * p + .25
    before = length + CELL
    x = before * .5 * (8 / (8 * p + 1) + 1 / p)
    atoms = [(x, 4, 8, .001, 0, 0), (x + 2.6, 4, 8, -.001, 0, 0)]
    step = segment(1, 1, selected=False)
    text = 'potential nep.txt\ntime_step .001\n' + step + f'change_box -{CELL} 0 0\n' + step
    files = {'model.xyz': model((before, 20, 20), atoms), 'nep.txt': potential, 'run.in': text}
    spec = dict(kind='short', name='geometry_resize', changing_box=True, selected=False,
                times=[.001, .002])
    yield Case('geometry_resize', 'geometry', files, partitions=ALL, spec=spec, verify=verify_resize)

    auto = 'potential nep.txt\ntime_step .001\n' + step
    for axis, excluded, pbc, box in (
            ('x', 'z', 'T T F', (length, 20, length + 18)),
            ('y', 'x', 'F T T', (length + 18, length, 20)),
            ('z', 'y', 'F F T', (length + 9, length + 18, length))):
        pair = []
        for offset in (-1.2, 1.2):
            pos = [5, 6, 7]
            pos['xyz'.index(axis)] = length / p + offset
            pair.append((*pos, .0002, 0, 0))
        files = {'model.xyz': model(box, pair, pbc), 'nep.txt': potential, 'run.in': auto}
        name = 'geometry_auto_' + axis
        spec = dict(kind='short', name=name, changing_box=False, selected=False, times=[.001])
        yield Case(name, 'geometry', files, partitions=(2, 3, 8), axis=axis, quick=axis == 'z', spec=spec)
        explicit = 'potential nep.txt\nensemble nve\nrun 1\n'
        yield Case('geometry_reject_' + excluded, 'geometry', {**files, 'run.in': explicit},
                   outputs=(), partitions=(2,), axis=excluded, kind='reject', reason='partition direction must be periodic',
                   quick=excluded == 'x')

    files = {'model.xyz': model((length - .5, 20, length + 18), atoms, 'T T F'),
             'nep.txt': potential, 'run.in': auto}
    yield Case('geometry_short_periodic', 'geometry', files, (), ALL, kind='reject', reason=MIN_CELLS)

    run = 'potential nep.txt\ntime_step .25\nensemble nve\nrun 1\n'
    shrink = run + 'change_box -.5 0 0\nensemble nve\nrun 1\n'
    for name, box, text, reason in (
            ('geometry_undersized', (length - .5, 20, 20), run, MIN_CELLS),
            ('geometry_small_box', (length, 11.9, 20), run, 'MultiGPU requires a large box.'),
            ('geometry_shrink', (length, 20, 20), shrink, MIN_CELLS)):
        files = {'model.xyz': model(box, atoms), 'nep.txt': potential, 'run.in': text}
        yield Case(name, 'geometry', files, (), ALL, kind='reject', reason=reason)
