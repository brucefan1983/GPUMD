from functools import partial
from itertools import product
import math

from cases import ALL
from checks import RESTART_SCHEMA, SCHEMA, check_trajectory, exact, lattice
from specs import Case, PROPERTIES


def model(length, axis, sites, charges=False, copies=1):
    d = 'xyz'.index(axis)
    edges = [length, 16, 16 * copies]
    edges[d], edges[0] = edges[0], edges[d]
    box = f'{edges[0]} 0 0 0 {edges[1]} 0 0 0 {edges[2]}'
    schema = 'species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1'
    if charges:
        schema += ':charge:R:1'
    lines = [str(len(sites)), f'pbc="T T T" Lattice="{box}" Properties={schema}']
    for i, (element, x, y, z, speed, q) in enumerate(sites):
        pos = [x % length, y, z]
        pos[d], pos[0] = pos[0], pos[d]
        vel = [.0003, -.0004, .0002]
        vel[d] = speed
        mass = {'O': 15.999, 'H': 1.008, 'Si': 28.085, 'C': 12.011}[element]
        fields = [element, *pos, mass + i * .00001, *vel, i % 2]
        if charges:
            fields.append(q)
        lines.append(' '.join(map(str, fields)))
    return '\n'.join(lines) + '\n'


def peroxide_ffield():
    values = [2, 3, 1, 2, 3, 0, 1, 1, 1, 1, 0, 0, 5, 0, 2, 3, 2, 1, 0, 2,
              1, 1, 0, 3, 2, 1, 0, 2, 6, .1, 2, 1, 1, .2, 0, 1, 0, 0, 2]
    lines = ['Synthetic peroxide', str(len(values)), *map(str, values), '2', '', '', '',
             'O .9 2 16 1.5 .08 1 .8 6', '5 2 2 2 0 8 16 2', '0 1 0 1 2 1 0 0', '-1 2 0 2 1 0 0 0',
             'H .7 1 1 1.2 .04 1 0 1', '5 2 1 2 0 4 14 1', '0 1 0 1 2 1 0 0', '-1 2 0 1 1 0 0 0',
             '3', '']
    for pair in ('1 1', '1 2', '2 2'):
        lines.extend([f'{pair} 40 5 0 -.3 0 1 0 .1', '2 -.2 4 0 -.018 6 1 0'])
    lines.extend(['0', '2', '2 1 1 70 12 1 .2 1 .1 2', '2 1 2 68 8 1 .2 1 .1 2',
                  '1', '2 1 1 2 3 2 1 -.3 1', '1', '1 2 1 1.9 -4 3 2'])
    return '\n'.join(lines) + '\n'


def peroxide(p, axis, precision, qeq, tabulate, outer=False, empty=False, copies=1, hbond=4):
    cutoff = 1.75 if outer else 5
    hbond = 0 if outer else hbond
    width = 5 * (max(cutoff, hbond) + 1) + .0625
    sites = []
    for k in range(1 if empty else p):
        edge = -width / 2 if empty else k * width
        first = ('O', edge - .0021, 6, 6, .018, -.25)
        second = ('O', edge + 1.48, 6, 6, .001, -.25)
        sites.extend((first, second) if k % 2 == 0 else (second, first))
        sites.extend([('H', edge - .88, 6.84, 6, .002, .25),
                      ('H', edge + 2.86, 6.15, 6.66, -.001, .25)])
        if not outer:
            sites.extend([('O', edge - 2.55, 7.8, 6.1, -.002, -.5),
                          ('H', edge - 3.2, 7.2, 6.7, .001, .25),
                          ('H', edge - 2.6, 8.86, 6.2, -.002, .25)])
    sites = [(element, x, y, z + 16 * i, speed, q)
             for i in range(copies) for element, x, y, z, speed, q in sites]
    sites.append(('O', -.0021 if empty else width / 2, 9, 8, .018, 0))
    wrapper = ('reaxff 2 O H\nffield ffield.reax\n'
               f'precision {precision}\nqeq {int(qeq)}\ntabulate {tabulate}\n'
               f'bond_cut {min(2, cutoff)}\nnonb_cut {cutoff}\nhbond_cut {hbond}\n')
    return {'potential.txt': wrapper, 'ffield.reax': peroxide_ffield(),
            'model.xyz': model(p * width, axis, sites, True, copies)}


def fcp(p, order=6, width=20.0625, missing=False, wide=False):
    sites, reference = [], []
    clusters = {n: [] for n in range(2, order + 1)}
    for k in range(p):
        edge = k * width
        a, b, c = range(len(sites), len(sites) + 3)
        for offset, dx, dy, dz in ((1.375, -.08, .045, -.06), (-.125, .1229, .06, -.02),
                                   (-1.625, .095, -.04, .07)):
            x = (edge + offset) % (p * width)
            reference.append(f'{x} 6 6')
            if missing and offset > 0:
                x = edge + 9
            speed = .018 + .005 * (k % 3) if offset == -.125 else .001
            sites.append(('Si', x + dx, 6 + dy * (1 - .06 * k), 6 + dz, speed, 0))
        clusters[2].extend([(a, c), (c, a), (b, a), (a, b), (b, b)])
        if order >= 3:
            clusters[3].extend([(a, b, c), (b, a, c), (c, a, b)])
        for n in range(4, order + 1):
            clusters[n].extend([(a, b) + (c,) * (n - 2), (b,) * n])
        if wide:
            d = len(sites)
            reference.append(f'{edge + 9} 6 6')
            sites.append(('Si', edge + 8.97, 6.01, 6.02, .001, 0))
            clusters[order].append((c, a, d) if order == 3 else (a, b, c, c, c, d))
    files = {'model.xyz': model(p * width, 'x', sites), 'fc/r0.in': '\n'.join(reference) + '\n',
             'potential.txt': f'fcp 1 Si\n{order} {min(order, 3)}\nfc\n'}
    for n, rows in clusters.items():
        records = [str(len(rows))] + [' '.join(map(str, row)) + ' 0' for row in rows]
        files[f'fc/clusters_order{n}.in'] = '\n'.join(records) + '\n'
        tensor = ['1']
        for indices in product(range(3), repeat=n):
            value = (4 + indices[0]) * 15 ** (n - 2) if len(set(indices)) == 1 else 0
            tensor.append(' '.join(map(str, (*indices, value))))
        files[f'fc/fcs_order{n}.in'] = '\n'.join(tensor) + '\n'
    return files


def chain(p, axis, method, empty=False, missing=False, drift=0):
    width = 30.0625
    lines = ['molecular 1 C', 'cutoff 5', 'types 2', '0 C', '1 C', 'pairs 3',
             '0 0 3.2 .003', '0 1 3.4 .005', '1 1 3.6 .004', 'bond_types 1', '0 23 1.53',
             'angle_types 1', '0 5 112.7', 'dihedral_types 1', '0 .03 3 0',
             'improper_types 1', '0 .05 -20']
    if method == 'pppm':
        lines.append('pppm .7')
    sites = []
    terms = {key: [] for key in ('atoms', 'bonds', 'angles', 'dihedrals', 'impropers', 'special_pairs')}
    for k in range(1 if empty else p):
        edge = k * width
        c, a, e, d, b = range(len(sites), len(sites) + 5)
        for x, y, z, t, q in ((1.53, 6, 6, 1, -.25), (-.59, 7.41, 6, 0, .125),
                              (14 if missing else 6.8, 7.2, 6.5, 1, .125),
                              (2.12, 6, 7.41, 0, -.25), (-.0021, 6, 6, 1, .25)):
            speed = drift + (.018 if x == -.0021 else -.001)
            sites.append(('C', edge + x, y, z, speed, 0))
            terms['atoms'].append((t, q if method else 0))
        terms['bonds'].extend([(a, b, 0), (b, c, 0), (c, d, 0)])
        terms['angles'].extend([(a, b, c, 0), (b, c, d, 0)])
        terms['dihedrals'].append((a, b, c, d, 0))
        terms['impropers'].append((b, a, c, d, 0))
        terms['special_pairs'].extend([(a, b, 0, 0), (b, c, 0, 0), (c, d, 0, 0), (a, c, 0, 0),
                                       (b, d, 0, 0), (a, d, .5, .5), (a, e, .4, .2)])
    records = []
    for key, rows in terms.items():
        records.append(f'{key} {len(rows)}')
        records.extend(' '.join(map(str, row)) for row in rows)
    return {'potential.txt': '\n'.join(lines) + '\n', 'topology.in': '\n'.join(records) + '\n',
            'model.xyz': model(p * width, axis, sites)}


def check_qeq(frame, cutoff):
    box = lattice(frame)[::4]
    data = frame['data']
    q, pos = data['charge'], data['pos']
    exact(abs(math.fsum(q)) < 5e-7 * len(q) and max(map(abs, q)) > .01, 'Invalid QEq charges')
    potentials = []
    for i, element in enumerate(data['species']):
        mu = 8 + 32 * q[i] if element == 'O' else 4 + 28 * q[i]
        for j, charge in enumerate(q):
            if i == j:
                continue
            r = math.sqrt(sum(math.remainder(pos[3 * i + d] - pos[3 * j + d], length) ** 2
                              for d, length in enumerate(box)))
            if r < cutoff:
                u = r / cutoff
                taper = (1 - u)**4 * (1 + 4 * u + 10 * u**2 + 20 * u**3)
                mu += charge * (332.06371 / 23.060549) * taper / (r**3 + 1)**(1 / 3)
        potentials.append(mu)
    exact(max(potentials) - min(potentials) < .0003, 'QEq electrochemical potentials differ')


def verify(axis, kind, path, p):
    schema = dict(SCHEMA)
    if kind != 'fcp':
        schema['charge'] = ('R', 1)
    initial, states = check_trajectory(path, schema, RESTART_SCHEMA)
    d = 'xyz'.index(axis)
    length = lattice(initial)[4 * d]
    old = initial['data']['pos'][d::3]
    new = states[-1]['data']['pos'][d::3]
    crossed = [(math.floor(x * p / length) % p, math.floor(y * p / length) % p) for x, y in zip(old, new)]
    exact((p - 1, 0) in crossed, f'{path}: missing periodic crossing')
    if kind == 'molecular':
        records = (path / 'topology.in').read_text().splitlines()
        expected = [float(line.split()[1]) for line in records[1:initial['n'] + 1]]
    elif kind == 'fixed':
        expected = list(initial['data']['charge'])
    for frame in states:
        data = frame['data']
        for key in ('force', 'potential', 'virial'):
            exact(max(map(abs, data[key])) > 1e-5, f'{path}: missing {key}')
        if kind == 'qeq':
            check_qeq(frame, 5)
        elif kind == 'fcp':
            for j in range(3):
                exact(abs(math.fsum(data['force'][j::3])) < 1e-8, f'{path}: total FCP force')
        else:
            exact(list(data['charge']) == expected, f'{path}: changed fixed charges')
    if kind == 'fcp':
        exact(max(new) > length, f'{path}: wrapped FCP coordinates')
    if kind == 'qeq':
        q = states[-1]['data']['charge']
        exact(abs(math.fsum(v for v, x in zip(q, new) if x < length / p)) > .001,
              f'{path}: expected nonneutral first partition')


def simulation(name, files, kind, axis='x', counts=(2, 3), quick=False, reason='', maximum=8, fallback=''):
    source = ' topology.in' if kind == 'molecular' else ''
    commands = [f'potential potential.txt{source}', 'time_step .025']
    if reason:
        commands.extend(['ensemble nve', 'dump_thermo 1', 'run 1'])
        files['run.in'] = '\n'.join(commands) + '\n'
        return Case(name, 'advanced', files, ('thermo.out',) if kind == 'fcp' else (), (2,), axis, kind='fallback' if kind == 'fcp' else 'reject',
                    reason='potential fcp.' if kind == 'fcp' else reason)
    fallback = fallback or {'fcp': 'potential fcp.', 'fixed': 'potential reaxff.', 'qeq': 'potential reaxff.'}.get(kind, '')
    fields = PROPERTIES if kind == 'fcp' else PROPERTIES + ' charge'
    for steps in (3, 4):
        commands += ['ensemble nve', 'dump_thermo 1', f'dump_xyz 1 state.xyz {fields}',
                     f'dump_restart {steps}', f'run {steps}']
    files['run.in'] = '\n'.join(commands) + '\n'
    return Case(name, 'advanced', files, partitions=counts, axis=axis, quick=quick, maximum=maximum,
                kind='fallback' if fallback else 'distributed', reason=fallback, verify=partial(verify, axis, kind))


def cases(repo, p):
    p = max(p, 2)
    yield simulation('fcp_harmonic', fcp(p, 2), 'fcp')
    yield simulation('fcp_sixth', fcp(p), 'fcp', counts=ALL, quick=True)
    yield simulation('fcp_third_span', fcp(p, 3, 32.0625, wide=True), 'fcp')
    yield simulation('fcp_sixth_span', fcp(p, 6, 32.0625, wide=True), 'fcp')
    yield simulation('fcp_cutoff', fcp(p, 2, width=15.5), 'fcp', reason='at least 8 cells')
    yield simulation('fcp_missing', fcp(p, 2, missing=True), 'fcp',
                     reason='FCP cluster extends beyond the available ghost atoms')
    sparse = chain(p, 'x', '')
    sparse['model.xyz'] = sparse['model.xyz'].replace(' 16 0 0 0 16"', ' 1024 0 0 0 1024"')
    yield simulation('molecular_sparse', sparse, 'molecular', counts=(2,), fallback='sparse molecular grid.')
    yield simulation('molecular_migration', chain(p, 'x', '', drift=8), 'molecular')
    yield simulation('molecular_pppm_migration', chain(p, 'x', 'pppm', drift=8), 'molecular')
    yield simulation('molecular_chain', chain(p, 'x', ''), 'molecular')
    yield simulation('molecular_ewald', chain(p, 'y', 'ewald'), 'molecular', 'y', quick=True,
                     fallback='molecular Ewald.')
    yield simulation('molecular_pppm', chain(p, 'x', 'pppm'), 'molecular', counts=ALL, quick=True)
    yield simulation('molecular_empty', chain(p, 'z', 'pppm', empty=True), 'molecular', 'z', (3, 8))
    yield simulation('molecular_missing', chain(p, 'x', 'pppm', missing=True), 'molecular',
                     reason='A molecular topology atom is outside the partition ghost region')
    yield simulation('reaxff_qeq', peroxide(p, 'x', 'double', True, 0), 'qeq', counts=ALL, quick=True)
    yield simulation('reaxff_table', peroxide(p, 'z', 'single', True, 4096), 'qeq', 'z', (2, 3, 8))
    yield simulation('reaxff_empty', peroxide(p, 'x', 'double', True, 4096, empty=True), 'qeq', counts=(2, 3, 8))
    yield simulation('reaxff_multiblock', peroxide(p, 'x', 'double', True, 0, copies=19, hbond=6),
                     'qeq', counts=(2,), maximum=2)
    yield simulation('reaxff_fixed', peroxide(p, 'y', 'single', False, 0), 'fixed', 'y', (2, 3, 8))
    yield simulation('reaxff_outer', peroxide(p, 'x', 'double', False, 4096, outer=True), 'fixed',
                     counts=(2, 3, 8), quick=True)
