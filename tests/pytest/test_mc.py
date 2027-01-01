"""Representative user-interface tests of canonical, SGC, VCSGC and grand canonical MC.

Ordinary MC verifies fixed particle count, composition and output consistency.
GCMC additionally verifies insertion/deletion, local trial energy, particle
selection and preservation of user input files. No tests invoke private kernels.
"""
from collections import Counter
from functools import partial
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read

from conftest import MODELS_DIR, make_bulk_C, make_bulk_perovskite

N_REAL = 1024

NUM_SWEEPS = 20

NUM_ACTIVE_CELLS = 1

ENERGY_TOLERANCE = 1e-3

def _write_atoms(path, atoms, labels=None, pbc='T T T'):
    cell = atoms.cell.array
    lattice = ' '.join(f'{x:.10f}' for x in cell.flatten())
    properties = 'species:S:1:pos:R:3' if labels is None else 'species:S:1:pos:R:3:group:I:1'
    lines = [
        f'{len(atoms)}',
        f'Lattice="{lattice}" pbc="{pbc}" Properties={properties}',
    ]
    for n, (symbol, position) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        line = f'{symbol} {position[0]:.10f} {position[1]:.10f} {position[2]:.10f}'
        if labels is not None:
            line += f' {labels[n]}'
        lines.append(line)
    path.write_text('\n'.join(lines) + '\n')

def _write_model(path):
    atoms = make_bulk_C().repeat(4)
    assert len(atoms) == N_REAL
    _write_atoms(path, atoms)

def _write_grouped_model(path):
    atoms = make_bulk_C().repeat(4)
    assert len(atoms) == N_REAL
    _write_atoms(path, atoms, [n % 2 for n in range(len(atoms))])

def _write_free_z_model(path):
    _write_atoms(path, make_bulk_C().repeat(4), pbc='T T F')

def _write_isolated_pair(path):
    lines = [
        '2',
        'Lattice="30 0 0 0 30 0 0 0 30" pbc="T T T" Properties=species:S:1:pos:R:3',
        'C 5 5 5',
        'C 20 20 20',
    ]
    path.write_text('\n'.join(lines) + '\n')

def _write_potential(path, energy_reference):
    potential = (MODELS_DIR / 'nep_C.txt').read_text()
    if energy_reference is not None:
        assert 'energy_reference 0\n' in potential
        potential = potential.replace(
            'energy_reference 0\n', f'energy_reference {energy_reference}\n'
        )
    path.write_text(potential)

def _run(tmp_path, gpumd_command, run_in, energy_reference=None, write_model=_write_model):
    _write_potential(tmp_path / 'nep_C.txt', energy_reference)
    write_model(tmp_path / 'model.xyz')
    (tmp_path / 'run.in').write_text(run_in)
    return subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)

def _read_mcmd(path):
    return np.loadtxt(path, ndmin=2)

def _read_auto_e0(stdout):
    match = re.search(r'auto isolated-atom energy e0 = (\S+) eV', stdout)
    assert match is not None, stdout
    return float(match.group(1))

def _gcmc_run_in(mc_line, ensemble='nvt_lan 300 300 100'):
    return (
        'potential nep_C.txt\n'
        'velocity 300 seed 11\n'
        'time_step 1\n'
        f'ensemble {ensemble}\n'
        f'{mc_line}\n'
        'dump_thermo 1\n'
        'dump_xyz 10 dump.xyz\n'
        'run 30\n'
    )

def _typewise_cutoff_potential():
    potential = (MODELS_DIR / 'nep_BaTiO3.txt').read_text()
    assert 'cutoff 6 4 86 26\n' in potential
    assert 'energy_reference 0 0 0\n' in potential
    return potential.replace('cutoff 6 4 86 26\n', 'cutoff 6 4 5 4 4.5 3.5 86 26\n').replace(
        'energy_reference 0 0 0\n', 'energy_reference -1.5 -2.5 -3.5\n'
    )

ENERGY_SYSTEMS = {
    'C': (
        lambda: (MODELS_DIR / 'nep_C.txt').read_text(),
        lambda: make_bulk_C().repeat(4),
        'C 12.011',
    ),
    'BaTiO3': (
        _typewise_cutoff_potential,
        lambda: make_bulk_perovskite().repeat(2),
        'O 15.999',
    ),
    'BaO': (
        _typewise_cutoff_potential,
        lambda: bulk('BaO', 'rocksalt', a=5.52, cubic=True).repeat(3),
        'O 15.999',
    ),
}

def _single_trial(run_dir, gpumd_command, potential, atoms, species, mu, insertion, parallel):
    run_dir.mkdir()
    (run_dir / 'nep.txt').write_text(potential)
    _write_atoms(run_dir / 'model.xyz', atoms)
    symbol, mass = species.split()
    a_plus = 0.999 if insertion else 0.001
    n_sep = 2 if parallel else 1
    option = ' parallel' if parallel else ''
    (run_dir / 'run.in').write_text(
        'potential nep.txt\n'
        'time_step 0.000001\n'
        'ensemble nve\n'
        f'mc gcmc 1 1 0.001 0.001 {a_plus} {n_sep} 1 {symbol} {mu:.10f} {mass} 0 seed 3{option}\n'
        'dump_thermo 1\n'
        'run 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=run_dir, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    mcmd = _read_mcmd(run_dir / 'mcmd.out')
    assert mcmd.shape[0] == 1 and mcmd[0, 2] == 1
    return mcmd[0, 1] == 1.0

def _potential_energy(run_dir, gpumd_command):
    (run_dir / 'run.in').write_text(
        'potential nep.txt\ntime_step 0.000001\nensemble nve\ndump_thermo 1\nrun 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=run_dir, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return np.loadtxt(run_dir / 'thermo.out', ndmin=2)[0, 2]


@pytest.mark.parametrize('mode', ['canonical', 'sgc', 'vcsgc'])
def test_mc_composition_and_output(tmp_path, gpumd_command, mode):
    """The public MC composition and the actual trajectory must agree."""
    potential = Path(__file__).resolve().parents[2] / 'potentials/nep' / (
        'Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt')
    assert potential.is_file(), potential
    atoms = bulk('Mo', 'bcc', a=3.16, cubic=True).repeat(4)
    species = ['Mo', 'Ta', 'V', 'W']
    symbols = species * (len(atoms) // len(species))
    np.random.default_rng(20261201).shuffle(symbols)
    atoms.set_chemical_symbols(symbols)
    _write_atoms(tmp_path / 'model.xyz', atoms)
    mc = f'mc {mode} 1 50 800 800'
    if mode != 'canonical':
        mc += ' 4 Mo 0 Ta -0.45 V 5 W -0.30'
        if mode == 'vcsgc':
            mc += ' 100'
    (tmp_path / 'run.in').write_text(
        f'potential {potential}\nvelocity 800 seed 20261201\n'
        'time_step 1\nensemble nvt_ber 800 800 100\n'
        f'{mc}\ndump_xyz 1 traj.xyz\ndump_thermo 1\nrun 2\n')
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    mcmd = _read_mcmd(tmp_path / 'mcmd.out')
    frames = read(tmp_path / 'traj.xyz', index=':')
    assert mcmd.shape == (2, 2 if mode == 'canonical' else 6)
    assert len(frames) == 2
    np.testing.assert_array_equal(mcmd[:, 0], [1, 2])
    assert np.isfinite(mcmd).all() and np.all((0 <= mcmd[:, 1]) & (mcmd[:, 1] <= 1))
    for row, frame in zip(mcmd, frames):
        assert len(frame) == len(atoms)
        counts = Counter(frame.get_chemical_symbols())
        assert set(counts) <= set(species)
        if mode == 'canonical':
            assert counts == Counter(symbols)
        else:
            np.testing.assert_allclose(row[2:], [counts[s] / len(atoms) for s in species],
                                       rtol=0, atol=1e-6)
    assert np.isfinite(np.loadtxt(tmp_path / 'thermo.out', ndmin=2)).all()


@pytest.mark.fast
@pytest.mark.parametrize(
    'run_in, message',
    [
        pytest.param('potential nep_C.txt\nmc gcmc 10 1 300 300 1.0 1 1 C -7 12.011 auto\nrun 10\n', 'a_plus should be in (0, 1)', id='probability'),
        pytest.param('potential nep_C.txt\nmc gcmc 10 1 300 300 0.5 1 1 H -7 1.008 auto\nrun 10\n', 'a gcmc species is not allowed in the NEP model', id='species'),
        pytest.param('potential nep_C.txt\nmc gcmc 10 1 300 300 0.5 1 1 C -7 12.011 auto parallel\nrun 10\n', 'n_sep of mc gcmc should be at least 2 with parallel', id='parallel-separation'),
        pytest.param('potential nep_C.txt\nmc gcmc 10 1 300 300 0.5 1 1 C -7 12.011 auto\nrun 15\n', 'should be a multiple of N_md', id='run-length'),
        pytest.param('potential nep_C.txt\nmc gcmc 10 1 300 300 0.5 1 1 C -7 12.011 auto\nmc canonical 10 10 300 300\nrun 10\n', 'mc gcmc should be the only mc keyword', id='mixed-mc'),
    ],
)
def test_gcmc_rejects_invalid_input(tmp_path, gpumd_command, run_in, message):
    result = _run(tmp_path, gpumd_command, run_in)
    assert result.returncode != 0, result.stdout + result.stderr
    assert message in result.stdout + result.stderr

def test_gcmc_rejects_a_nonperiodic_box(tmp_path, gpumd_command):
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in('mc gcmc 10 1 300 300 0.5 1 1 C -100 12.011 auto seed 3'),
        write_model=_write_free_z_model,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'mc gcmc needs periodic boundaries in all directions' in result.stdout + result.stderr

def test_gcmc_keeps_an_existing_original_model(tmp_path, gpumd_command):
    original = tmp_path / 'model.xyz.original'
    original.write_text('keep\n')
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in('mc gcmc 10 1 300 300 0.5 1 1 C -100 12.011 auto seed 3'),
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'model.xyz.original already exists' in result.stdout + result.stderr
    assert original.read_text() == 'keep\n'

def test_gcmc_keeps_an_existing_subrun_file(tmp_path, gpumd_command):
    subrun = tmp_path / 'gcmc_subrun.xyz'
    subrun.write_text('keep\n')
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in('mc gcmc 10 1 300 300 0.5 1 1 C -100 12.011 auto seed 3'),
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'gcmc_subrun.xyz already exists' in result.stdout + result.stderr
    assert subrun.read_text() == 'keep\n'
    assert not (tmp_path / 'model.xyz.original').exists()

def test_gcmc_rejects_skipped_group_id(tmp_path, gpumd_command):
    run = _gcmc_run_in('mc gcmc 10 1 300 300 0.5 1 1 C 0 12.011 auto group 0 3')
    result = _run(tmp_path, gpumd_command, run, write_model=_write_grouped_model)
    assert result.returncode == 1
    assert 'existing group ID or the next consecutive ID' in result.stderr
    assert not (tmp_path / 'model.xyz.original').exists()


@pytest.mark.parametrize('last_labels,missing_method', [
    ('2 0', 0),
    ('0 2', 1),
    ('0 0', None),
])
def test_gcmc_group_deletion(tmp_path, gpumd_command, last_labels, missing_method):
    def write_model(path):
        path.write_text(
            '4\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" Properties=species:S:1:pos:R:3:group:I:2\n'
            'C 5 5 5 0 0\nC 5 15 15 0 0\nC 15 5 5 1 1\n'
            f'C 15 15 15 {last_labels}\n'
        )

    setup = 'potential nep_C.txt\ntime_step 0.000001\nensemble nve\n'
    delete = 'mc gcmc 1 128 300 300 0.001 1 1 C -100 12.011 auto seed 3 group 0 1\nrun 1\n'
    result = _run(tmp_path, gpumd_command, setup + delete, write_model=write_model)
    model = tmp_path / 'model.xyz'
    if missing_method is not None:
        assert result.returncode == 1, result.stdout + result.stderr
        assert f'Group 1 of grouping method {missing_method} is empty.' in result.stderr
        original = read(tmp_path / 'model.xyz.original', format='extxyz')
        np.testing.assert_array_equal(read(model).arrays['group'], original.arrays['group'])
        return

    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(read(model).arrays['group'], np.zeros((3, 2), dtype=int))
    restart = tmp_path / 'restart'
    restart.mkdir()
    insert = 'mc gcmc 1 1 300 300 0.999 1 1 C 100 12.011 auto seed 3 group 0 1\nrun 1\n'
    result = _run(restart, gpumd_command, setup + insert, write_model=partial(shutil.copyfile, model))
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(read(restart / 'model.xyz').arrays['group'],
                                  [[0, 0], [0, 0], [0, 0], [1, 0]])


def test_gcmc_writes_outputs_at_the_steps_of_the_whole_run(tmp_path, gpumd_command):
    run_in = (
        'potential nep_C.txt\n'
        'velocity 300 seed 11\n'
        'change_box 0\n'
        'time_step 1\n'
        'ensemble nvt_lan 300 300 100\n'
        'mc gcmc 10 1 300 300 0.5 1 1 C -100 12.011 auto seed 3\n'
        'dump_thermo 5\n'
        'dump_xyz 20 dump.xyz\n'
        'run 60\n'
    )
    result = _run(tmp_path, gpumd_command, run_in)
    assert result.returncode == 0, result.stdout + result.stderr

    assert result.stdout.count('Change box:') == 1
    assert result.stdout.count('Initialized velocities with input T') == 1
    thermo = np.loadtxt(tmp_path / 'thermo.out', ndmin=2)
    assert thermo.shape[0] == 12
    assert np.isfinite(thermo).all()
    assert (tmp_path / 'run.in').read_text() == run_in
    assert not (tmp_path / 'run.in.original').exists()
    assert not (tmp_path / 'gcmc_subrun.xyz').exists()
    assert (tmp_path / 'model.xyz.original').exists()
    counts = _read_mcmd(tmp_path / 'mcmd.out')[:, 3].astype(int).tolist()
    frames = read(tmp_path / 'dump.xyz', index=':')
    assert [len(frame) for frame in frames] == [counts[0], counts[2], counts[4]]

def test_gcmc_low_chemical_potential_deletes_atoms(tmp_path, gpumd_command):
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in(f'mc gcmc 10 {NUM_SWEEPS} 300 300 0.5 1 1 C -100 12.011 auto seed 3'),
    )
    assert result.returncode == 0, result.stdout + result.stderr

    mcmd = _read_mcmd(tmp_path / 'mcmd.out')
    assert mcmd.shape == (3, 6)
    assert mcmd[:, 0].tolist() == [10, 20, 30]
    assert np.all(mcmd[:, 2] == NUM_SWEEPS * NUM_ACTIVE_CELLS)
    counts = mcmd[:, 3].astype(int).tolist()
    assert np.all(mcmd[:, 4] == 0.0)
    assert np.all(np.diff([N_REAL] + counts) <= 0)
    assert counts[-1] < N_REAL

    frames = read(tmp_path / 'dump.xyz', index=':')
    assert [len(frame) for frame in frames] == [N_REAL] + counts[:-1]

    final = read(tmp_path / 'model.xyz')
    assert len(final) == counts[-1]
    assert set(final.get_chemical_symbols()) == {'C'}

def test_gcmc_high_chemical_potential_inserts_atoms(tmp_path, gpumd_command):
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in(
            f'mc gcmc 10 {NUM_SWEEPS} 300 300 0.5 2 1 C 100 12.011 auto '
            'parallel seed 5 overlap_cutoff 1 C 1.0'
        ),
    )
    assert result.returncode == 0, result.stdout + result.stderr

    mcmd = _read_mcmd(tmp_path / 'mcmd.out')
    assert mcmd.shape == (3, 7)
    assert mcmd[:, 0].tolist() == [10, 20, 30]
    assert np.all(mcmd[:, 2] == NUM_SWEEPS * NUM_ACTIVE_CELLS)
    counts = mcmd[:, 3].astype(int).tolist()
    assert np.all(mcmd[:, 5] == 0.0)
    assert np.all(np.diff([N_REAL] + counts) >= 0)
    assert counts[-1] > N_REAL

    frames = read(tmp_path / 'dump.xyz', index=':')
    assert [len(frame) for frame in frames] == [N_REAL] + counts[:-1]
    assert len(read(tmp_path / 'model.xyz')) == counts[-1]

@pytest.mark.parametrize('mc_line', [
        f'mc gcmc 10 {NUM_SWEEPS} 300 300 0.5 2 1 C -100 12.011 auto parallel seed 5 '
        'overlap_cutoff 1 C 2.0',
    ], ids=['parallel'])
def test_gcmc_overlap_cutoff_rejects_deletions(tmp_path, gpumd_command, mc_line):
    result = _run(tmp_path, gpumd_command, _gcmc_run_in(mc_line))
    assert result.returncode == 0, result.stdout + result.stderr

    mcmd = _read_mcmd(tmp_path / 'mcmd.out')
    assert mcmd.shape == (3, 7)
    assert np.all(mcmd[:, 3] == N_REAL)
    assert np.all(mcmd[:, 5] == 0.0)
    np.testing.assert_array_equal(mcmd[:, 6], mcmd[:, 2])

@pytest.mark.parametrize('mu', [-100])
def test_gcmc_group_option_selects_the_exchanged_atoms(tmp_path, gpumd_command, mu):
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in(
            f'mc gcmc 10 {NUM_SWEEPS} 300 300 0.5 1 1 C {mu} 12.011 auto seed 3 group 0 1'
        ),
        write_model=_write_grouped_model,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    counts = _read_mcmd(tmp_path / 'mcmd.out')[:, 3].astype(int).tolist()
    assert counts[-1] != N_REAL
    labels = read(tmp_path / 'model.xyz').arrays['group']
    assert np.sum(labels == 0) == N_REAL // 2
    assert np.sum(labels == 1) == N_REAL // 2 + counts[-1] - N_REAL

@pytest.mark.parametrize(
    'ensemble, checks',
    [
        pytest.param('npt_mttk temp 300 600 iso 0 3 tperiod 100 pperiod 1000', [('t_start is (\\S+), t_stop is (\\S+),', [(300, 400), (400, 500), (500, 600)]), ('xx : p_start is (\\S+), p_stop is (\\S+),', [(0, 1), (1, 2), (2, 3)])], id='npt_mttk'),
    ],
)
def test_gcmc_splits_the_ensemble_schedule_over_the_whole_run(
    tmp_path, gpumd_command, ensemble, checks
):
    result = _run(
        tmp_path,
        gpumd_command,
        _gcmc_run_in('mc gcmc 10 1 300 600 0.5 1 1 C -100 12.011 auto seed 3', ensemble=ensemble),
    )
    assert result.returncode == 0, result.stdout + result.stderr

    for pattern, expected in checks:
        targets = [tuple(map(float, match)) for match in re.findall(pattern, result.stdout)]
        np.testing.assert_allclose(targets, expected)

def test_gcmc_auto_e0_is_the_isolated_atom_energy(tmp_path, gpumd_command):
    result = _run(
        tmp_path,
        gpumd_command,
        'potential nep_C.txt\n'
        'time_step 1\n'
        'ensemble nve\n'
        'mc gcmc 1 1 300 300 0.5 3 1 C 100 12.011 auto seed 3\n'
        'dump_thermo 1\n'
        'run 1\n',
        energy_reference=-5.0,
        write_model=_write_isolated_pair,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    e0 = _read_auto_e0(result.stdout)
    thermo = np.loadtxt(tmp_path / 'thermo.out', ndmin=2)
    assert thermo[0, 2] / 2 == pytest.approx(e0, abs=1e-4)

@pytest.mark.parametrize('mc_line', [
        f'mc gcmc 10 {NUM_SWEEPS} 300 300 0.5 2 1 C 100 12.011 auto '
        'parallel seed 5 overlap_cutoff 1 C 1.0',
    ], ids=['parallel-insertion'])
def test_gcmc_auto_e0_cancels_the_energy_reference(tmp_path, gpumd_command, mc_line):
    outputs = {}
    for energy_reference in (0.0, 1000.0):
        run_dir = tmp_path / f'reference_{energy_reference:g}'
        run_dir.mkdir()
        result = _run(
            run_dir, gpumd_command, _gcmc_run_in(mc_line), energy_reference=energy_reference
        )
        assert result.returncode == 0, result.stdout + result.stderr
        outputs[energy_reference] = (
            _read_auto_e0(result.stdout),
            _read_mcmd(run_dir / 'mcmd.out'),
        )

    e0_without, mcmd_without = outputs[0.0]
    e0_with, mcmd_with = outputs[1000.0]
    assert e0_with - e0_without == pytest.approx(1000.0, abs=1e-2)
    np.testing.assert_array_equal(mcmd_with, mcmd_without)

@pytest.mark.parametrize('system, insertion, parallel', [
    pytest.param('C', True, False, id='C-insertion-serial'),
    pytest.param('C', False, True, id='C-deletion-parallel'),
    pytest.param('BaTiO3', False, False, id='BaTiO3-deletion-serial'),
    pytest.param('BaO', True, True, id='BaO-insertion-parallel'),
])
def test_gcmc_energy_change_matches_the_full_system_energy(
    tmp_path, gpumd_command, system, insertion, parallel
):
    """At T = 0.001 K and e0 = 0, a trial is accepted only on one side of mu = dU (insertion) or
    mu = -dU (deletion), so rerunning the same trial at mu on both sides of the full-system dU
    pins the local energy change of the trial to it. BaTiO3 and BaO use species-dependent cutoffs,
    and BaO also a compact model without Ti, which renumbers O."""
    make_potential, make_atoms, species = ENERGY_SYSTEMS[system]
    potential = make_potential()
    atoms = make_atoms()

    def accepted(name, mu):
        return _single_trial(
            tmp_path / name, gpumd_command, potential, atoms, species, mu, insertion, parallel
        )

    sign = 1.0 if insertion else -1.0
    assert accepted('forced', sign * 1e6)
    energy_before = np.loadtxt(tmp_path / 'forced' / 'thermo.out', ndmin=2)[0, 2]
    after_dir = tmp_path / 'after'
    after_dir.mkdir()
    (after_dir / 'nep.txt').write_text(potential)
    shutil.copy(tmp_path / 'forced' / 'model.xyz', after_dir / 'model.xyz')
    delta_u = _potential_energy(after_dir, gpumd_command) - energy_before

    threshold = sign * delta_u
    tolerance = max(ENERGY_TOLERANCE, 1e-5 * abs(delta_u))
    assert accepted('above', threshold + tolerance) == insertion
    assert accepted('below', threshold - tolerance) != insertion


@pytest.mark.parametrize('mode', ['canonical', 'sgc'])
def test_mc_many_trial_centers(tmp_path, gpumd_command, mode):
    potential = (MODELS_DIR / 'nep_BaTiO3.txt').read_text()
    if mode == 'canonical':
        atoms = bulk('O', 'fcc', a=3.55, cubic=True).repeat((14, 8, 8))
        selected = [0, len(atoms) // 2]
        atoms[selected[0]].symbol = 'Ba'
        atoms[selected[1]].symbol = 'Ti'
        cutoff = '11 4 530 18'
        options = ''
    else:
        atoms = bulk('Ba', 'fcc', a=3.55, cubic=True).repeat(10)
        keep = atoms.get_distances(0, np.arange(len(atoms)), mic=True) > 9.5
        keep[0] = True
        atoms = atoms[keep]
        atoms[0].symbol = 'O'
        atoms[1].symbol = 'Ti'
        selected = [np.linalg.norm(atoms.positions - 17.75, axis=1).argmin()]
        cutoff = '4 3 4 3 14 3 18 12'
        options = ' 2 Ba 0 Ti 0'
    labels = np.zeros(len(atoms), dtype=int)
    labels[selected] = 1
    distances = [atoms.get_distances(i, np.arange(len(atoms)), mic=True) for i in selected]
    assert (np.min(distances, axis=0) < (11 if mode == 'canonical' else 14)).sum() > 1000
    _write_atoms(tmp_path / 'model.xyz', atoms, labels)
    (tmp_path / 'nep.txt').write_text(potential.replace('cutoff 6 4 86 26', 'cutoff ' + cutoff))
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\nvelocity 300 seed 11\ntime_step 0.000001\nensemble nve\n'
        f'mc {mode} 1 1 300 300{options} group 0 1\ndump_thermo 1\nrun 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read_mcmd(tmp_path / 'mcmd.out')[0, 1] in (0, 1)
    assert np.isfinite(np.loadtxt(tmp_path / 'thermo.out')).all()


def test_mc_neighbor_limit_after_type_change(tmp_path, gpumd_command):
    potential = (MODELS_DIR / 'nep_BaTiO3.txt').read_text()
    (tmp_path / 'nep.txt').write_text(
        potential.replace('cutoff 6 4 86 26', 'cutoff 3 3 5 3 3 3 1 1')
    )
    # The Ba -> Ti trial raises the radial cutoff for all six O atoms from 3 to 4.
    oxygen = 10 + 3.5 * np.vstack((np.eye(3), -np.eye(3)))
    atoms = Atoms('BaTiO6', positions=[[10, 10, 10], [2, 2, 2], *oxygen],
                  cell=[20, 20, 20], pbc=True)
    _write_atoms(tmp_path / 'model.xyz', atoms, [1] + [0] * 7)
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\ntime_step 0.000001\nensemble nve\n'
        'mc sgc 1 1 300 300 2 Ba 0 Ti 0 group 0 1\nrun 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'MC trial' in result.stderr and 'radial neighbor count' in result.stderr
    assert 'is 6, exceeding the model limit of 5' in result.stderr


@pytest.mark.parametrize('option', ['', ' parallel'], ids=['serial', 'parallel'])
def test_gcmc_insertion_neighbor_limit(tmp_path, gpumd_command, option):
    # Each C starts with six angular neighbors. Every insertion adds a seventh to a nearby C.
    atoms = bulk('C', 'sc', a=3.1).repeat(4)
    _write_atoms(tmp_path / 'model.xyz', atoms)
    potential = (MODELS_DIR / 'nep_C.txt').read_text()
    (tmp_path / 'nep.txt').write_text(
        potential.replace('cutoff 7 4 358 71', 'cutoff 4 3.2 64 2')
    )
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\ntime_step 0.000001\nensemble nve\n'
        f'mc gcmc 1 1 300 300 0.999 2 1 C 0 12.011 0 seed 3{option}\nrun 1\n'
    )
    result = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'MC trial' in result.stderr and 'angular neighbor count' in result.stderr
    assert 'exceeding the model limit of 6' in result.stderr
