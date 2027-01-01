from checks import exact, frames, numbers, thermo_rows
from specs import Case, PROPERTIES
from systems import silicon


def rows(filename):
    return [numbers(line.split(), str(filename)) for line in filename.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]


def verify_mc(path, p):
    data = rows(path / 'mcmd.out')
    exact([row[0] for row in data] == [1, 2], f'{path}: expected two MC steps')
    thermo_rows(path / 'thermo.out', 4)


def verify_subruns(path):
    lines = (path / 'run.log').read_text(errors='replace').splitlines()
    actual = [line for line in lines if line.startswith('Running sub-run ')]
    exact(actual == ['Running sub-run 1 / 2.', 'Running sub-run 2 / 2.'], f'{path}: {actual}')


def verify_gcmc(path, p):
    verify_subruns(path)
    data = rows(path / 'mcmd.out')
    exact([row[0] for row in data] == [1, 2], f'{path}: expected two GCMC steps')
    thermo_rows(path / 'thermo.out', 2)


def verify_deposit(path, p):
    verify_subruns(path)
    for i in range(2):
        counts = [frame['n'] for frame in frames(path / f'deposited_{i}.xyz')]
        exact(counts == [2 + i], f'{path}: unexpected atom count after sub-run {i + 1}')


def verify_replica(path, p):
    data = rows(path / 'remd_thermo.out')
    exact(len(data) == 3 and all(len(row) == 7 for row in data), f'{path}: malformed REMD output')
    for step, row in enumerate(data):
        exact(row[0] == step and sorted((row[1], row[4])) == [300, 320],
              f'{path}: invalid REMD step or temperature ladder {row}')


def inputs(model, potential, commands, extra=None):
    files = {'model.xyz': model, 'nep.txt': potential, 'run.in': '\n'.join(commands) + '\n'}
    files.update(extra or {})
    return files


def cases(repo, p):
    fixtures = repo / 'tests/regression/gpumd/fixtures'
    systems = fixtures / 'systems'
    potentials = repo / 'potentials/nep'
    potential = potentials / 'Si_2022_NEP4_3body.txt'
    si = systems / 't10_si_elastic.xyz'
    pot = 'potential nep.txt'
    nve = 'ensemble nve'
    setup = [pot, 'velocity 300 seed 187', 'time_step .01']
    md = [nve, 'dump_thermo 1', 'run 2']
    static = 'compute_cohesive 1 1.001 6'

    def fallback(name, reason, model, commands, outputs, source=potential, extra=None, verify=None):
        return Case('dispatch_' + name, 'dispatch', inputs(model, source, commands, extra),
                    outputs=outputs, partitions=(2,), kind='fallback', reason=reason,
                    verify=verify, quick=name == 'mc')

    yield fallback('nonperiodic', 'no periodic direction.', silicon(nx=10, pbc='F F F'),
                   [pot, 'time_step .01', nve, 'dump_thermo 1', 'dump_restart 1',
                    'dump_xyz 1 state.xyz ' + PROPERTIES, 'run 2'],
                   ('thermo.out', 'restart.xyz', 'state.xyz'))
    copper = (systems / 'cu_grouped.xyz').read_text().replace('Cu ', 'Ni ', 8)
    unep = potentials / 'Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt'
    yield fallback('mc', 'mc.', copper, ['replicate 3 3 3'] + setup + md +
                   ['mc canonical 1 1 300 300', 'dump_restart 1'] + md,
                   ('thermo.out', 'mcmd.out', 'restart.xyz'), unep, verify=verify_mc)
    yield fallback('pimd', 'ensemble pimd.', si,
                   setup + ['ensemble pimd 4 300 320 20', 'dump_thermo 1', 'run 2'], ('thermo.out',))
    yield fallback('static_d3', 'dftd3.', si,
                   setup[:2] + ['dftd3 pbe 5 4 bj', 'time_step 1e-12'] + md + [static],
                   ('thermo.out', 'cohesive.out'))
    gcmc = 'mc gcmc 1 1 300 300 .5 1 1 Si -4 28.085 0 seed 721 overlap_cutoff 1 Si 2'
    yield fallback('gcmc', 'mc gcmc.', si, setup + [gcmc] + md,
                   ('thermo.out', 'mcmd.out', 'model.xyz'), verify=verify_gcmc)
    yield fallback('deposit', 'deposit.', systems / 'deposition_lj_no_velocity.xyz',
                   ['deposit 1 -1 0 file add_atoms.txt'] + setup[:2] + ['time_step 1e-20', nve, 'run 1'],
                   ('deposited_0.xyz', 'deposited_1.xyz'), fixtures / 'potentials/neighbor_alias_lj.txt',
                   {'add_atoms.txt': fixtures / 'deposition/add_atoms_ar.txt'}, verify_deposit)

    replica = [pot, 'time_step .1', 'multi_replica remd replicas 2 exchange 1 temp 300 320',
               'ensemble nvt_bdp 300 320 100', 'run 2']
    yield Case('dispatch_replica', 'dispatch', inputs(si, potential, replica), outputs=(),
               partitions=(2,), kind='replica', verify=verify_replica, quick=True)

    model = silicon()
    vacuum = model.replace('16.32 0 0 0 16.32', '16.32 0 0 0 400')
    exact(vacuum != model, 'Vacuum test requires a long periodic z axis')
    yield Case('vacuum', 'dispatch', inputs(vacuum, potential, [pot, 'time_step .01', nve,
               'dump_thermo 1', 'dump_restart 1', 'dump_xyz 1 state.xyz ' + PROPERTIES, 'run 1']),
               partitions=(2, 3), quick=True)
    yield fallback('group_correct', 'correct_velocity.', model, [pot, 'correct_velocity 10 0'] + md,
                   ('thermo.out',))
    yield fallback('random', 'add_random_force.', model, [pot, 'add_random_force .0001'] + md,
                   ('thermo.out',))
    matching = [pot, pot, 'potential_mode sum', 'time_step .01', nve,
                'dump_thermo 1', 'dump_restart 1', 'dump_xyz 1 state.xyz ' + PROPERTIES, 'run 1']
    yield Case('matching_axes', 'dispatch', inputs(model, potential, matching), partitions=(2,))
    valid = [pot, nve, 'run 1']
    conflict = [pot + ' x', pot + ' y', 'potential_mode sum']
    velocity_error = 'velocity must appear before'
    for name, commands, reason in (
            ('late_velocity', [pot, nve, 'velocity 300', 'run 1'], f'run.in line 3: {velocity_error}'),
            ('second_velocity', [pot, 'velocity 300', 'velocity 400', nve, 'run 1'],
             'velocity can only appear once'),
            ('velocity_after_minimize', [pot, 'minimize fire 1e-6 2', 'velocity 300', nve, 'run 1'],
             f'run.in line 3: {velocity_error}'),
            ('late_potential', valid + [pot], 'all potential commands must appear before'),
            ('missing_mode', [pot] + valid, 'Multiple potentials require'),
            ('missing_ensemble', [pot, 'run 1'], 'An ensemble must be specified'),
            ('invalid_axis', [pot + ' xy'], 'partition direction'),
            ('conflict', conflict + [nve, 'run 1'], 'Remove the partition direction.'),
            ('invalid_axis_fallback', [pot + ' xy', static], 'partition direction'),
            ('conflict_fallback', conflict + [static], 'Remove the partition direction.')):
        yield Case(name, 'errors', inputs(model, potential, commands), outputs=(), partitions=(2,),
                   kind='reject', reason=reason, quick=name == 'conflict_fallback')

    for name, value, commands in (('non_integer', 'oops', valid), ('zero', '0', valid),
                                  ('nine', '9', valid), ('bad_count_fallback', '9', valid + [static])):
        reason = 'should be an integer' if name == 'non_integer' else 'between 1 and 8'
        yield Case(name, 'errors', inputs(model, potential, commands), outputs=(), partitions=(2,),
                   kind='invalid_count', reason=reason, spec={'value': value}, quick=name == 'non_integer')

    text = potential.read_text()
    exact('cutoff 5 5 53 53' in text, f'{potential}: unexpected Si cutoff')
    for key, counts in (('radial', '1 53'), ('angular', '53 1')):
        tiny = text.replace('cutoff 5 5 53 53', 'cutoff 5 5 ' + counts, 1)
        yield Case('overflow_' + key, 'errors', inputs(model, tiny, valid), outputs=(), partitions=(2,),
                   kind='reject', reason=f'NEP {key} neighbor count for atom', quick=True,
                   spec=dict(neighbor_limit=5))
