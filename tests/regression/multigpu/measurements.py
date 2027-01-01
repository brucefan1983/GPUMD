import math
import re
import subprocess
from array import array
from functools import lru_cache, partial

from checks import RESTART_SCHEMA, SCHEMA, check_identity, exact, frames, header, metric, numbers, select
from specs import Case, PROPERTIES
from systems import silicon


NVT = 'nvt_ber 300 300 100'
STATE = ('state.xyz', 'restart.xyz', 'thermo.out')


def table(path, count, width):
    rows = [numbers(line.split(), str(path)) for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    exact(len(rows) == count and all(len(row) == width for row in rows),
          f'{path}: expected {count} rows of {width} fields')
    return rows


def check_shape(filename, rows, columns, path, p):
    data = table(path / filename, rows, columns)
    exact(any(any(row) for row in data), f'{path / filename}: no signal')


def check_shc(path, p, groups=1):
    results = table(path / 'shc.out', 207 * groups, 3)
    for i in range(groups):
        rows = results[i * 207:(i + 1) * 207]
        for data in (rows[:199], rows[199:]):
            exact(any(any(row[1:]) for row in data), f'{path}: zero spectral heat current')
        exact(rows[99][0] == 0 and rows[-1][0] == 100, f'{path}: SHC time or frequency grid')


def snapshot_commands(interval):
    return [f'dump_xyz {interval} group0.xyz group 0 0 {PROPERTIES}',
            f'dump_xyz {interval} all.xyz {PROPERTIES}',
            f'dump_xyz {interval} group1.xyz group 0 1 {PROPERTIES}']


def check_history(path, p):
    check_snapshots(path, p)
    initial, = frames(path / 'model.xyz')
    final, = frames(path / 'state.xyz')
    start = initial['data']['pos'][::3]
    end = final['data']['pos'][::3]
    exact(all(abs(x - y) > 110 for x, y in zip(start, end)), f'{path}: missing periodic crossing')
    msd = table(path / 'msd.out', 4, 13)
    sdc = table(path / 'sdc.out', 4, 7)
    for group in range(2):
        speed = [vx for vx, label in zip(initial['data']['vel'][::3], initial['data']['group'])
                 if label == group]
        v2 = math.fsum(v * v for v in speed) / len(speed)
        for lag, row in enumerate(msd):
            exact(math.isclose(row[1 + 6 * group], v2 * lag * lag, rel_tol=6e-6, abs_tol=1e-12),
                  f'{path}: ballistic MSD changed for group {group} at lag {lag}')
            if group == 1:
                exact(math.isclose(sdc[lag][1], v2 * 1e6, rel_tol=6e-6),
                      f'{path}: velocity correlation changed at lag {lag}')


def history_migration():
    rows = ['6', 'pbc="T T T" Lattice="220.8 0 0 0 30 0 0 0 30" '
            'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1']
    for i, vx in enumerate((.71, -.82, -.93, .64, .75, .86)):
        x = (-vx * (i + 1.5)) % 220.8
        rows.append(f'Si {x} {4 + 10 * (i % 3)} {7 + 15 * (i // 3)} 28.085 {vx} 0 0 {i % 2}')
    commands = ['potential lj.txt', 'time_step 1', 'ensemble nve', 'compute_msd 1 4 all_groups 0',
                'compute_sdc 1 4 group 0 1', *snapshot_commands(5), 'dump_restart 10',
                f'dump_xyz 10 state.xyz {PROPERTIES}', 'run 10']
    files = {'model.xyz': '\n'.join(rows) + '\n', 'lj.txt': 'lj 1 Si\n0.1 2.1 4.5\n',
             'run.in': '\n'.join(commands) + '\n'}
    outputs = ('state.xyz', 'restart.xyz', 'group0.xyz', 'all.xyz', 'group1.xyz', 'msd.out', 'sdc.out')
    return Case('history_migration', 'measurements', files, outputs, (2, 3, 8), verify=check_history)


def check_snapshots(path, p):
    initial, = frames(path / 'model.xyz')
    full = list(frames(path / 'all.xyz'))
    last, = frames(path / 'state.xyz')
    restart, = frames(path / 'restart.xyz')
    exact(len(full) == 2 and full[-1]['data'] == last['data'], f'{path}: wrong final frame')
    exact(full[0]['data']['pos'] != last['data']['pos'], f'{path}: stale frame')
    for key in RESTART_SCHEMA:
        exact(restart['data'][key] == last['data'][key], f'{path}: inconsistent restart {key}')
    for group in (0, 1):
        ids = [i for i, g in enumerate(initial['data']['group']) if g == group]
        selected = list(frames(path / f'group{group}.xyz'))
        exact(len(selected) == len(full), f'{path}: wrong group frame count')
        for sample, reference in zip(selected, full):
            check_identity(sample, initial, ids, SCHEMA)
            for key in ('virial', 'stress', 'energy', 'time'):
                exact(sample['meta'][key] == reference['meta'][key], f'{path}: wrong frame {key}')
            for key, (_, width) in SCHEMA.items():
                expected = select(reference['data'][key], ids, width)
                exact(list(sample['data'][key]) == expected, f'{path}: wrong group {group} {key}')


def check_bias_update(path, p):
    before, = frames(path / 'before.xyz')
    after, = frames(path / 'state.xyz')
    exact(before['data']['pos'] == after['data']['pos'], f'{path}: PLUMED changed positions')
    for key in ('force', 'virial'):
        exact(before['data'][key] != after['data'][key], f'{path}: stale PLUMED {key}')
    exact(header(before, 'virial', 9) != header(after, 'virial', 9), f'{path}: stale total virial')


def check_cg(path, p):
    samples = list(frames(path / 'train.xyz'))
    exact(len(samples) == 2, f'{path}: expected two coarse-grained frames')
    for train in samples:
        exact(train['schema'] == {'species': ('S', 1), 'pos': ('R', 3), 'force': ('R', 3)}
              and train['data']['species'] == ['Si'] * 3, f'{path}: unexpected coarse-grained beads')
        header(train, 'energy', 1)
        header(train, 'virial', 9)
    count = int((path / 'model.xyz').read_text().splitlines()[0])
    totals = [0] * 4
    for line in (path / 'rc.coord.out').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            step, symbol, coordination, atoms = line.split()
            exact(1 <= int(step) <= 4 and symbol == 'Si' and 0 <= int(coordination) <= 4,
                  f'{path}: unexpected coordination entry {line}')
            totals[int(step) - 1] += int(atoms)
    exact(totals == [count] * 4, f'{path}: incomplete coordination totals {totals}')


def check_cna(selected, path, p):
    initial, = frames(path / 'model.xyz')
    count = initial['data']['group'].count(1) if selected else initial['n']
    rows = table(path / 'cna.out', 2, 8 if selected else 6)
    for step, row in enumerate(rows, 1):
        exact(row[0] == step and sum(row[1:]) == count and all(v >= 0 and v.is_integer() for v in row),
              f'{path}: CNA counts do not account for the selected atoms at step {step}')


def check_cmass(path, p):
    frame, = frames(path / 'state.xyz')
    data = frame['data']
    ids = [i for i, g in enumerate(data['group']) if g == 1]
    mass = math.fsum(data['mass'][i] for i in ids)
    center = [math.fsum(data['mass'][i] * data['unwrapped_position'][3 * i + d] for i in ids) / mass
              for d in range(3)]
    rows = table(path / 'cmass.out', 4, 4)
    exact(all(abs(row[0] - i * .00005) < 1e-12 for i, row in enumerate(rows, 1)),
          f'{path}: unexpected center-of-mass sample times')
    result = metric(rows[-1][1:], center, 1e-8, 1e-10)
    exact(not result['exceedances'], f'{path}: group center of mass differs from XYZ: {result}')


def check_bias(path, p):
    for step, row in zip((0, 2, 4, 6), table(path / 'bias.out', 4, 23)):
        exact(row[0] == step, f'{path}: unexpected bias step {row[0]}')
        x, y = row[1:3]
        energy = .04 * (x - 2.4)**2 + .0001 * (y - 80)**2 + .01 * (x - 2.1)**2
        for value in (sum(row[3:6]), row[11], row[13] - row[12]):
            exact(math.isclose(value, energy, rel_tol=2e-8, abs_tol=1e-9),
                  f'{path}: bias energy at step {step} is {value}, expected {energy}')


def check_modal(filename, samples, path, p):
    rows = table(path / filename, samples * 4, 5)
    exact(all(not any(row) for row in rows[2::4]), f'{path}: nonzero value in empty frequency bin')
    for index in (0, 1, 3):
        exact(any(any(row) for row in rows[index::4]), f'{path}: missing modes in bin {index}')


@lru_cache(maxsize=3)
def eigenvectors(n, project=False):
    frequencies = (-.8, -3.2, 1.4, .1, -3.6, 1.8, .3, -1.2, 3.3, .7, .4, -1.5)
    stride = 2 if project else 1
    data = array('f', [0.0]) * (3 * n * stride)
    for mode, frequency in enumerate(frequencies):
        data[mode] = math.copysign((2 * math.pi * frequency)**2, frequency)
        angle = math.pi * (mode + 1) / (3 * n)
        scale = math.sqrt(2.0 / (3 * n))
        for i in range(3 * n):
            data.append(scale * math.cos(angle * (i + .5)))
            if project:
                data.append(0)
    return data.tobytes()


def modal_cases():
    centers = (110.398125, 110.401875, 13, 57, 139, 203)
    rows = [str(2 * len(centers)), 'pbc="T T T" Lattice="220.8 0 0 0 30 0 0 0 30" '
            'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3']
    for i, x in enumerate(centers):
        y = 20 if i == 1 else 7
        dx = 2.45 + .035 * i
        a, b = (x + dx, x) if i == 1 else (x, x - dx)
        rows.append(f'Si {a} {y} 8 {26 + i} {.01 if i == 0 else .001} .002 -.001')
        rows.append(f'C {b} {y + .72 + .03 * i} 8.8 12.011 {-.01 if i == 1 else -.002} -.001 .002')
    model = '\n'.join(rows) + '\n'
    for name, ensemble, action, output, samples in (
            ('gkma_signed', 'nve', 'compute_gkma 1 1 12', 'heatmode.out', 4),
            ('hnema', NVT, 'compute_hnema 1 2 .001 0 0 1 12', 'kappamode.out', 2)):
        for suffix, selection in (('', ''), ('_range', ' atom_range 0 0')):
            commands = ['potential lj.txt', 'time_step .125', 'ensemble ' + ensemble,
                        action + ' f_bin_size 1' + selection,
                        'dump_xyz 4 state.xyz precision double mass velocity force potential virial', 'run 4']
            files = {'model.xyz': model, 'run.in': '\n'.join(commands) + '\n',
                     'lj.txt': 'lj 2 Si C\n' + '.1 2.1 4.5\n' * 4,
                     'eigenvector.in': eigenvectors(len(centers), project=not selection)}
            yield Case(name + suffix, 'measurements', files, ('state.xyz', output), (2, 3),
                       kind='fallback', reason=action.split()[0] + '.',
                       verify=partial(check_modal, output, samples), limits={output: (1e-7, 5e-4)},
                       spec={'control': name} if selection else {})

    commands = ['potential lj.txt', 'time_step .02', 'ensemble nve', 'compute_msd 1 4',
                'compute_shc 1 100 0 8 100',
                'compute_sdc 1 4', 'run 104']
    files = {'model.xyz': model, 'run.in': '\n'.join(commands) + '\n',
             'lj.txt': 'lj 2 Si C\n' + '.1 2.1 4.5\n' * 4}
    yield Case('history_widths', 'measurements', files,
               ('msd.out', 'shc.out', 'sdc.out'), (2, 3), verify=check_history_widths)


def check_history_widths(path, p):
    check_shc(path, p)
    for name in ('msd.out', 'sdc.out'):
        check_shape(name, 4, 7, path, p)


def netcdf(path):
    text = subprocess.check_output(['ncdump', '-p', '9,17', str(path)], text=True, timeout=60)
    header, data = text.split('data:', 1)
    records = {}
    for key, block in re.findall(r'^\s*(\w+)\s*=\s*(.*?);', data, re.S | re.M):
        records[key] = block if '"' in block else numbers(block.split(','), f'{path}: {key}')
    required = {'coordinates', 'time', 'velocities', 'forces', 'potential_energy', 'mass',
                'type', 'virial', 'group_labels', 'unwrapped_coordinates'}
    exact(required <= records.keys() and len(records['time']) == 2, f'{path}: NetCDF schema or frame count')
    return header, records


def compare_netcdf(path, reference):
    head, actual = netcdf(path / 'traj.nc')
    baseline, expected = netcdf(reference / 'traj.nc')
    exact(head == baseline and actual.keys() == expected.keys(), 'NetCDF metadata differs')
    limits = {'virial': .002, 'velocities': .02, 'forces': .0005 * 96.48533212331 / 4.184,
              'potential_energy': .00005, 'coordinates': .00002, 'unwrapped_coordinates': .00002}
    metrics = {}
    for key, values in actual.items():
        target = expected[key]
        if isinstance(target, str) or key in ('type', 'mass', 'group_labels'):
            exact(values == target, f'NetCDF {key} mismatch')
        else:
            rtol = 2e-5 if key in ('virial', 'forces') else 0
            result = metric(values, target, limits.get(key, 1e-6), rtol)
            exact(not result['exceedances'], f'NetCDF {key}: {result}')
            metrics['traj.nc:' + key] = result
    return metrics


def check_measurement(verify, path, p):
    initial, = frames(path / 'model.xyz')
    for filename, schema in (('state.xyz', SCHEMA), ('restart.xyz', RESTART_SCHEMA)):
        frame, = frames(path / filename)
        check_identity(frame, initial, range(initial['n']), schema)
    if verify:
        verify(path, p)


def cases(repo, p):
    potential = repo / 'potentials/nep/Si_2022_NEP4_3body.txt'
    bulk = silicon()
    moving = silicon(nx=44, crossing=True)

    def case(name, actions, outputs, model=bulk, steps=4, dt='.05', ensemble='nve', prefix=(),
             extra=None, verify=None, **options):
        commands = ['potential nep.txt', *prefix, 'time_step ' + dt, 'ensemble ' + ensemble, *actions,
                    f'dump_thermo {steps}', f'dump_restart {steps}',
                    f'dump_xyz {steps} state.xyz {PROPERTIES}', f'run {steps}']
        files = {'model.xyz': model, 'run.in': '\n'.join(commands) + '\n', 'nep.txt': potential}
        files.update(extra or {})
        return Case(name, 'measurements', files, STATE + tuple(outputs),
                    verify=partial(check_measurement, verify), **options)

    yield case('snapshots', snapshot_commands(2), ('group0.xyz', 'all.xyz', 'group1.xyz'), model=moving,
               dt='.15', partitions=(2, 3, 8), verify=check_snapshots)
    yield case('shared_pairs', ['compute_rdf 4 41 1', 'compute_adf 1 36 .1 3',
                                'compute_angular_rdf 4 40 36 1', 'compute_sro 1 3 4.1'],
               ('rdf.out', 'adf.out', 'angular_rdf.out', 'sro.out'), steps=2,
               dt='1e-10', partitions=(2, 3))
    yield case('shared_structure', ['compute_cna 1 cutoff 3 group 0 1', 'compute_rdf 3 48 1',
                                   'compute_adf 1 36 .1 3'],
               ('cna.out', 'rdf.out', 'adf.out'), steps=2, dt='1e-10', partitions=(2, 3))

    positions = [(1, 10, 10), (319, 10, 10), (1, 12, 10), (2, 10, 10), (178, 23, 23)]
    model = ('5\nLattice="320 0 0 0 36 0 0 0 36" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n' +
             ''.join(f'Ar {x} {y} {z} 0 0 0\n' for x, y, z in positions))
    commands = 'potential lj.txt\ntime_step 0\nensemble nve\ncompute_orientorder 1 nnn 2 1 4\nrun 1\n'
    yield Case('orientorder_ties', 'measurements',
               {'model.xyz': model, 'lj.txt': 'lj 1 Ar\n0 1 7\n', 'run.in': commands},
               ('orientorder.out',), (2, 3))
    yield case('orientorder_hex_average', ['compute_orientorder 1 cutoff 3 1 4 0x1'], ['orientorder.out'],
               partitions=(2,), steps=1, kind='fallback', reason='structure cutoff.')
    yield case('orientorder_hex_count', ['compute_orientorder 1 cutoff 3 0x1 4'], ['orientorder.out'],
               partitions=(2,), steps=1)

    yield case('cluster', ['compute_cluster 1 3 histo 6'], ['cluster.out'],
               kind='fallback', reason='compute_cluster.', steps=2, dt='1e-10')
    yield case('cluster_group', ['compute_cluster 1 3 min_size 2 histo 6 group 0 1 types Si'],
               ['cluster.out'], kind='fallback', reason='compute_cluster.', steps=2, dt='1e-10')

    transport = ['compute_msd 1 4 all_groups 0', 'compute_sdc 1 4', 'compute_dos 1 4 100',
                 'compute_hac 1 4 1', 'compute_viscosity 1 4', 'compute_ic 1 4 0 1']
    correlations = ('msd.out', 'sdc.out', 'mvac.out', 'dos.out', 'hac.out', 'viscosity.out', 'ic.out')
    yield case('correlations', transport, correlations, model=moving, steps=8, quick=True,
               prefix=('time_step 1e-12', 'ensemble ' + NVT, 'run 1'), partitions=(2, 3, 8))
    yield history_migration()
    yield case('hnemd', ['compute_hnemd 2 .0001 0 0'], ['kappa.out'], ensemble=NVT, repeat=True,
               verify=partial(check_shape, 'kappa.out', 2, 5))
    yield case('hnemdec', ['compute_hnemdec 0 2 .0001 0 0'], ['onsager.out'], ensemble=NVT,
               model=silicon(uniform=True), verify=partial(check_shape, 'onsager.out', 2, 6))
    yield case('shc', ['compute_shc 1 100 0 8 100'], ['shc.out'], ensemble=NVT, steps=104,
               dt='.02', verify=check_shc)
    yield case('shc_groups', ['compute_shc 1 100 2 8 100 group 0 -1'], ['shc.out'], ensemble=NVT,
               model=silicon(nx=24, crossing=True), steps=104, dt='.02', verify=partial(check_shc, groups=2))

    structure = ['compute_rdf 5 80 1', 'compute_adf 1 40 .1 3', 'compute_angular_rdf 5 64 48 1',
                 'compute_cna 1 cutoff 3', 'compute_sro 1 3 4.1',
                 'compute_xrd 1 1.54 spacing .3 .3 .3', 'compute_orientorder 1 cutoff 3 2 4 6']
    selected = ['compute_cna 1 adaptive rc_max 5 diamond group 0 1',
                'compute_orientorder 1 nnn 4 2 4 6 1 1 1',
                'compute_xrd 1 1.54 spacing .3 .3 .3 group 0 1',
                'compute_angular_rdf 5 64 48 1 atom 0 0', 'compute_adf 1 40 0 0 0 .1 3 .1 3']
    for name, actions in (('structure', structure), ('selected_structure', selected)):
        outputs = [action.split()[0].removeprefix('compute_') + '.out' for action in actions]
        yield case(name, actions, outputs, dt='1e-10', steps=2, verify=partial(check_cna, actions is selected),
                   kind='fallback' if actions is selected else 'distributed',
                   reason='structure cutoff.' if actions is selected else '')

    yield case('cna_diamond_limit', ['compute_cna 1 adaptive rc_max 2.5 diamond group 0 1'], ['cna.out'],
               partitions=(2,), steps=2, dt='1e-10', verify=partial(check_cna, True))
    yield case('adf_later_wide', ['compute_adf 1 40 0 0 0 .1 3 .1 3 0 0 0 .1 3 3 5.01'], ['adf.out'],
               prefix=('time_step .05', 'ensemble nve', 'run 1'), partitions=(2,), steps=1,
               kind='fallback', reason='structure cutoff.', verify=partial(check_shape, 'adf.out', 40, 3))

    for method in ('npt_ber', 'npt_scr'):
        ensemble = method + ' 300 300 100 0 100 1000'
        yield case(method + '_structure', ['compute_rdf 4.75 48 1', 'compute_cna 1 cutoff 3 group 0 1',
                   'compute_orientorder 1 cutoff 3 2 4 6'], ['rdf.out', 'cna.out', 'orientorder.out'],
                   ensemble=ensemble, partitions=(2, 3), steps=2, dt='.01')
        yield case(method + '_wide', ['compute_rdf 4.751 48 1'], ['rdf.out'], ensemble=ensemble,
                   partitions=(2,), kind='fallback', reason='structure cutoff.')
    yield case('mirror_structure', ['compute_rdf 3 48 1'], ['rdf.out'], partitions=(2,),
               ensemble='wall_mirror vp .01', model=silicon(axis='y', pbc='F T T', width=6),
               kind='fallback', reason='structure analysis with a moving mirror.')
    yield case('triclinic_structure', ['compute_rdf 4 48 1', 'compute_orientorder 1 cutoff 2.37 1 4 1'],
               ['rdf.out', 'orientorder.out'], model=silicon(skew=.25), steps=2,
               ensemble='npt_ber 300 300 100 0 0 0 0 0 0 100 100 100 100 100 100 1000')
    yield case('wide_rdf', ['compute_rdf 5.1 48 1'], ['rdf.out'], partitions=(2,),
               kind='fallback', reason='structure cutoff.')
    bins = ['compute_chunk 1 2 bin/1d x lower 10 temperature density/number density/mass vx fx',
            'compute_cmass 1 group 0 1', 'dump_shock_nemd interval 2 bin_size 11']
    profiles = ['compute_chunk.out', 'cmass.out', 'temperature_hist.txt', 'pxx_hist.txt',
                'pyy_hist.txt', 'pzz_hist.txt', 'density_hist.txt', 'vp_hist.txt']
    yield case('bins', bins, profiles, verify=check_cmass, quick=True)
    yield case('bins_npt', bins[:2], profiles[:2], ensemble='npt_ber 300 300 100 0 100 1000',
               model=moving, verify=check_cmass)
    external = ['add_force 0 0 .1 0 0', 'add_efield 0 1 .001 0 0 charge', 'electron_stop stop.txt']
    yield case('spring_com', ['add_spring ghost_com 0 1 .001 0 0 couple .2 0 .1 0 0'],
               ['spring_gm0_g1_s0.out'], model=moving, partitions=(2,), kind='fallback', reason='add_spring.')
    yield case('external', external, [], model=silicon(crossing=True, charge=True),
               partitions=(2,), extra={'stop.txt': '3 0.000001 1\n0.0001\n0.0002\n0.0003\n'})
    yield case('spring_atom', ['add_spring ghost_atom 0 1 .001 0 0 couple .2 0 .1 0 0'],
               ['spring_gm0_g1_s0.out'], model=moving, partitions=(2,), kind='fallback', reason='add_spring.')
    yield case('indenter', ['add_indenter .1 sphere 40 8 8 3 1 2 indent.out'], ['indent.out'])
    yield case('netcdf', [f'dump_netcdf 2 traj.nc {PROPERTIES}'], ['traj.nc'], feature='netcdf')

    x = [float(line.split()[1]) for line in moving.splitlines()[2:]]
    a, b = x.index(max(x)), x.index(min(x))
    dist = [abs(value - .42 * x[a]) for value in x]
    c = dist.index(min(dist))
    sampling = ['start fresh', 'output bias.out 2', f'cv across distance atoms {a} {b} pbc on',
                f'cv other distance atoms {a} {c} pbc off',
                'bias first harmonic arg across center 2.4 kappa 0.08',
                'bias second harmonic arg other center 80 kappa 0.0002',
                'bias third harmonic arg across center 2.1 kappa 0.02']
    yield case('enhanced_sampling', ['enhanced_sampling bias.in'], ['bias.out'], steps=6, model=moving,
               extra={'bias.in': '\n'.join(sampling) + '\n'}, verify=check_bias, kind='fallback', reason='enhanced_sampling.',
               limits={'bias.out': (3e-5, 3e-4)})
    plumed = [f'd: DISTANCE ATOMS={a + 1},{b + 1}', 'b: RESTRAINT ARG=d AT=0.25 KAPPA=60',
              'PRINT ARG=d,b.bias STRIDE=1 FILE=colvar.out']
    yield case('plumed_classical', ['plumed bias.dat 1 0'], ['colvar.out'], model=moving,
               ensemble=NVT, extra={'bias.dat': '\n'.join(plumed) + '\n'}, feature='plumed', kind='fallback', reason='plumed.')
    yield case('plumed_snapshot', [f'dump_xyz 2 before.xyz {PROPERTIES}', 'plumed bias.dat 2 0'],
               ['before.xyz', 'colvar.out'], model=moving, steps=2, verify=check_bias_update,
               extra={'bias.dat': '\n'.join(plumed) + '\n'}, feature='plumed', kind='fallback', reason='plumed.')
    react = ['dump_cg 2 0', 'compute_react_count 1 rc radius Si:2.2 valence Si:4 perception mutual']
    outputs = ['train.xyz', 'rc.species.out', 'rc.bond.out', 'rc.coord.out']
    yield case('cg_react_count', react, outputs, model=silicon(nx=44), ensemble=NVT, verify=check_cg,
               extra={'bead_name.txt': 'Si\n' * len(x)}, limits={'train.xyz': (3e-5, 3e-4)})

    modes = {'eigenvector.in': eigenvectors(len(x))}
    yield case('gkma', ['compute_gkma 1 2 11 bin_size 3 atom_range 0 0'], ['heatmode.out'],
               kind='fallback', reason='compute_gkma.', model=moving, extra=modes, verify=partial(check_shape, 'heatmode.out', 16, 5),
               limits={'heatmode.out': (3e-5, 3e-4)})
    yield from modal_cases()
