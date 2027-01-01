"""Ensemble input validation and representative numerical integration tests through gpumd."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from spin_analytic_model import REFERENCE_MODEL, analytic_model, structure
from spin_fixtures import FIXTURE
from spin_runtime_helpers import base_model as _base_model
from validate_spin_glsd_runtime import damping
from validate_spin_multigpu import frame
import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input


MD_PREFIX = 'replicate 6 6 6\n' + POTENTIAL + 'velocity 300 seed 20260916\n'
MD_SETUP = MD_PREFIX + 'time_step 0.2\n'


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            POTENTIAL + 'ensemble no_such_integrator\n',
            'Invalid ensemble type.',
            id='invalid_unknown_ensemble',
        ),
        pytest.param(
            POTENTIAL + 'ensemble npt_mttk temp 300 300 aniso 0 0 couple bad tperiod 100 '
            'pperiod 1000\n',
            'Wrong inputs for couple keyword.',
            id='invalid_mttk_couple',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nphug x 0 0 tperiod 0\n',
            'tperiod must be positive.',
            id='invalid_nphug_tperiod',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nphug x 0 0 pperiod -1\n',
            'pperiod must be positive.',
            id='invalid_nphug_pperiod',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_nhc 300 20 20 0 0\n',
            'Source and sink cannot be the same group.',
            id='invalid_heat_same_group',
        ),
        pytest.param(
            POTENTIAL + 'ensemble pimd 3 300 300 20\n',
            'number of beads should be an even number.',
            id='invalid_pimd_odd_beads',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300 20\n'
            'move 2 0.0001 0 0\n'
            'run 1\n'
            '\n',
            'It is not allowed to have moving group but no fixed group.',
            id='invalid_move_without_fix',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_ttm 300 20 20 0 2 0 0 1.0 1.0 0.005 0.02 0.0 100.0 '
            '1 1 1 300\n',
            'TTM metal group cannot overlap with the heat source or sink group.',
            id='invalid_ttm_overlap',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve extra\n',
            'ensemble nve should have 0 parameter.',
            id='invalid_nve_parameter',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300\n',
            'ensemble nvt_ber should have 3 parameters.',
            id='invalid_nvt_ber_parameter_count',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nvt_ber 300 300 0.5\n',
            'Temperature coupling should >= 1.',
            id='invalid_nvt_ber_coupling',
        ),
        pytest.param(
            MD_SETUP + 'ensemble npt_ber 300 300 20 0 100\n',
            'ensemble npt_ber should have 6, 10, or 16 parameters.',
            id='invalid_npt_ber_parameter_count',
        ),
        pytest.param(
            MD_SETUP + 'ensemble npt_ber 300 300 20 0 0 1000\n',
            'elastic modulus should > 0.',
            id='invalid_npt_ber_modulus',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_nhc 300 300\n',
            'ensemble nvt_nhc should have 3 parameters.',
            id='invalid_nvt_nhc_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_bdp 300 300\n',
            'ensemble nvt_bdp should have 3 parameters.',
            id='invalid_nvt_bdp_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_lan 300 300\n',
            'ensemble nvt_lan should have 3 parameters.',
            id='invalid_nvt_lan_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_bao 300 300\n',
            'ensemble nvt_bao should have 3 parameters.',
            id='invalid_nvt_bao_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_lan 300 20 20 0.0 0.6 0.0 1.0 0.0 1.0 0.4 1.0 0.0 '
            '1.0 0.0 1.0\n',
            'Heat source and sink regions cannot overlap.',
            id='invalid_heat_lan_region_overlap',
        ),
        pytest.param(
            POTENTIAL + 'ensemble nvt_qtb 300 300\n',
            'ensemble nvt_qtb should have 3 required parameters plus optional key-value pairs.',
            id='invalid_nvt_qtb_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble npt_scr 300 300 20 0 100\n',
            'ensemble npt_scr should have 6, 10, or 16 parameters.',
            id='invalid_npt_scr_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble heat_hybrid nhc lan 300 20\n',
            'ensemble heat_hybrid needs at least 7 parameters.',
            id='invalid_heat_hybrid_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble ttm 0 0 1.0 1.0 0.005 0.02 0.0 100.0 1 1 1\n',
            'ensemble ttm should have 12 required parameters plus optional key-value pairs.',
            id='invalid_ttm_parameter_count',
        ),
        pytest.param(
            POTENTIAL + 'ensemble pimd 4 300 300\n',
            'ensemble pimd should have 4, 7, 11, or 17 parameters, optionally followed by '
            'eco omega_max_cm1.',
            id='invalid_pimd_parameter_count',
        ),
        pytest.param(
            'replicate 6 6 6\n'
            'potential potential.txt\n'
            'ensemble rpmd 4\n'
            'run 1\n',
            'Cannot use RPMD or TRPMD before PIMD',
            id='invalid_rpmd_before_pimd',
        ),
        pytest.param(
            MD_PREFIX + 'time_step 0.1\n'
            'ensemble pimd 4 300 300 20\n'
            'run 1\n'
            'ensemble pimd 6 300 300 20\n'
            'run 1\n',
            'Cannot change the number of beads for PIMD runs',
            id='invalid_pimd_change_beads',
        ),
        pytest.param(
            MD_SETUP + 'run 1\n',
            'An ensemble must be specified before each run.',
            id='invalid_run_without_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n'
            'run 1\n'
            'run 1\n',
            'An ensemble must be specified before each run.',
            id='invalid_second_run_without_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n'
            'ensemble nve\n'
            'run 1\n',
            'Only one ensemble can be specified before each run.',
            id='invalid_duplicate_ensemble',
        ),
        pytest.param(
            MD_SETUP + 'ensemble nve\n',
            'The last ensemble is not followed by a run.',
            id='invalid_ensemble_without_run',
        ),
    ],
)
def test_ensemble_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'ensemble\n' + POTENTIAL,
            "Keyword 'ensemble' requires an ensemble type.",
            id='parsing_bare_ensemble',
        ),
        pytest.param(
            'ensemble msst\n' + POTENTIAL,
            'ensemble msst requires a direction and a shock velocity.',
            id='parsing_dangling_msst_required',
        ),
        pytest.param(
            'ensemble msst x 1 qmass\n' + POTENTIAL,
            'Missing value for qmass keyword.',
            id='parsing_dangling_msst_qmass',
        ),
        pytest.param(
            'ensemble nvt_mttk temp 300 300 tperiod\n' + POTENTIAL,
            'Missing value for tperiod keyword.',
            id='parsing_dangling_mttk_tperiod',
        ),
        pytest.param(
            'ensemble nvt_mttk temp 300\n' + POTENTIAL,
            'Keyword temp requires two values.',
            id='parsing_dangling_mttk_temp_pair',
        ),
        pytest.param(
            'ensemble ti_as tswitch\n' + POTENTIAL,
            'Missing value for tswitch keyword.',
            id='parsing_dangling_ti_as_tswitch',
        ),
        pytest.param(
            'ensemble ti_rs tequil\n' + POTENTIAL,
            'Missing value for tequil keyword.',
            id='parsing_dangling_ti_rs_tequil',
        ),
        pytest.param(
            'ensemble nphug p0\n' + POTENTIAL,
            'Missing value for p0 keyword.',
            id='parsing_dangling_nphug_p0',
        ),
        pytest.param(
            'ensemble ti spring Si\n' + POTENTIAL,
            'Spring type requires a force constant.',
            id='parsing_dangling_ti_spring_pair',
        ),
        pytest.param(
            'ensemble ti_spring spring\n' + POTENTIAL,
            'Spring keyword requires at least one type and force constant pair.',
            id='parsing_empty_ti_spring_alias',
        ),
        pytest.param(
            'ensemble ti_liquid sigmasqrd\n' + POTENTIAL,
            'Missing value for sigmasqrd keyword.',
            id='parsing_dangling_ti_liquid_sigmasqrd',
        ),
        pytest.param(
            'ensemble wall_mirror vp\n' + POTENTIAL,
            'Missing value for vp keyword.',
            id='parsing_dangling_wall_mirror_vp',
        ),
        pytest.param(
            'ensemble wall_piston thickness\n' + POTENTIAL,
            'Missing value for thickness keyword.',
            id='parsing_dangling_wall_piston_thickness',
        ),
        pytest.param(
            'ensemble wall_harmonic k\n' + POTENTIAL,
            'Missing value for k keyword.',
            id='parsing_dangling_wall_harmonic_k',
        ),
    ],
)
def test_ensemble_option_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


GPUMD = Path(os.environ.get("GPUMD_COMMAND", Path(__file__).parents[2] / "src" / "gpumd"))

K_B = 8.617343e-5

TIME_UNIT_CONVERSION = 1.018051e1


def _run_wall(tmp_path, gpumd_command, wall, steps, atoms):
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    (tmp_path / 'model.xyz').write_text(
        f'{len(atoms)}\nLattice="60 0 0 0 20 0 0 0 20" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n'
        + ''.join(f'Ar {x} 10 10 40 {vx} 0 0\n' for x, vx in atoms))
    (tmp_path / 'run.in').write_text(
        POTENTIAL + f'time_step 1\nensemble {wall}\n'
        f'dump_xyz {steps} state.xyz precision double velocity force\nrun {steps}\n')
    subprocess.run([gpumd_command], cwd=tmp_path, check=True, timeout=60)
    return np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=(1, 4, 7))


def test_wall_harmonic(tmp_path, gpumd_command):
    data = _run_wall(tmp_path, gpumd_command, 'wall_harmonic vp 1 k 10', 2,
                     [(0.005, 0), (25, 0.003)])
    mass = 40 * TIME_UNIT_CONVERSION**2
    force1 = 10 * (0.01 - 0.005)
    x = 0.005 + force1 / mass
    force2 = 10 * (0.02 - x)
    vx = (force1 + 0.5 * force2) / mass
    np.testing.assert_allclose(data, [[x, vx, force2], [25.006, 0.003, 0]], rtol=0, atol=1e-12)


def test_wall_mirror(tmp_path, gpumd_command):
    data = _run_wall(tmp_path, gpumd_command, 'wall_mirror vp 1', 1,
                     [(0.015, -0.02), (25, 0.003)])
    np.testing.assert_allclose(data, [[0.025, 0.04, 0], [25.003, 0.003, 0]], rtol=0, atol=1e-12)


def test_wall_mirror_before_force(tmp_path, gpumd_command):
    data = _run_wall(tmp_path, gpumd_command, 'wall_mirror vp 1', 1,
                     [(0.005, 0), (2.01, 0)])
    r = 2.01 - 0.015
    force = 24 * (r**-7 - 2 * r**-13)
    np.testing.assert_allclose(data[:, 0], [0.015, 2.01], rtol=0, atol=1e-12)
    np.testing.assert_allclose(data[:, 2], [force, -force], rtol=1e-6)


def _run_si_actions(directory, gpumd_command, commands):
    root = Path(__file__).resolve().parents[2]
    model = root / 'tests/regression/gpumd/fixtures/systems/t10_diamond_si.xyz'
    shutil.copyfile(model, directory / 'model.xyz')
    shutil.copyfile(root / 'potentials/nep/Si_2022_NEP4_3body.txt', directory / 'potential.txt')
    (directory / 'run.in').write_text(POTENTIAL + 'velocity 300 seed 20260916\n' + commands)
    subprocess.run([gpumd_command], cwd=directory, check=True, timeout=120)


@pytest.mark.parametrize('sigma_squared', [1.0, 3.24])
def test_ti_liquid_neighbor_range(tmp_path, gpumd_command, sigma_squared):
    _run_si_actions(
        tmp_path, gpumd_command,
        'time_step 0.1\n'
        f'ensemble ti_liquid temp 1000 tperiod 20 tequil 2 tswitch 4 press 0 sigmasqrd {sigma_squared} p 1\n'
        'dump_xyz 1 frames.xyz precision double force\nrun 12\n'
        'minimize sd -1 1\nensemble nve\ndump_thermo 1\nrun 1\n')
    frames = (tmp_path / 'frames.xyz').read_text().splitlines()
    count = int(frames[0])
    assert len(frames) == 12 * (count + 2)
    length = float(frames[1].split('Lattice="')[1].split()[0])
    first, second = np.triu_indices(count, 1)
    expected = []
    for step in (2, 3, 4, 5, 6, 8, 9, 10, 11):
        start = step * (count + 2) + 2
        positions = np.loadtxt(frames[start:start + count], usecols=(1, 2, 3))
        delta = positions[first] - positions[second]
        delta -= length * np.rint(delta / length)
        reduced = np.sum(delta ** 2, axis=1) / sigma_squared
        expected.append(-8.6173e-5 * 1000 * np.log1p(-np.exp(-reduced[reduced < 16])).sum() / count)
    observed = np.loadtxt(tmp_path / 'ti_liquid.csv', delimiter=',', skiprows=1, usecols=3)
    np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=0)
    thermo = np.loadtxt(tmp_path / 'thermo.out')
    assert thermo.shape == (18,) and np.isfinite(thermo).all()


def test_action_sampling_across_runs(tmp_path, gpumd_command):
    _run_si_actions(
        tmp_path, gpumd_command,
        'time_step 0\nensemble nve\nadd_force 0 0 0.125 0 0\n'
        'compute_rdf 4.5 50 2\ncompute_adf 3 30 0 3.0\n'
        'dump_xyz 6 driven.xyz precision double force\nrun 6\n'
        'ensemble nve\ncompute_rdf 4.5 50 2\ncompute_adf 3 30 0 3.0\n'
        'dump_xyz 6 free.xyz precision double force\nrun 6\n')
    driven = np.loadtxt(tmp_path / 'driven.xyz', skiprows=2, usecols=(4, 5, 6))
    free = np.loadtxt(tmp_path / 'free.xyz', skiprows=2, usecols=(4, 5, 6))
    np.testing.assert_allclose(driven, free + [0.125, 0, 0], rtol=0, atol=1e-12)
    for name, rows in [('rdf.out', 50), ('adf.out', 60)]:
        data = np.loadtxt(tmp_path / name)
        assert len(data) == 2 * rows
        assert np.isfinite(data).all() and np.any(data[:, 1:] > 0)
        np.testing.assert_allclose(data[:rows], data[rows:], rtol=1e-5, atol=1e-6)


def _spin_fixture_model():
    return (FIXTURE / "c3l2s2_fege.nep").read_text()

def _prepare_tspin_case(case_dir, run_input, model_text=None):
    case_dir.mkdir()
    (case_dir / "nep.txt").write_text(_spin_fixture_model().replace("spin_type Fe\n", "spin_type Fe Ge\n"))
    (case_dir / "model.xyz").write_text(
        model_text if model_text is not None else _base_model())
    (case_dir / "run.in").write_text(run_input)
    return subprocess.run(
        [str(GPUMD)],
        cwd=case_dir,
        capture_output=True,
        text=True,
        check=False)

def _read_tspin_frame(path):
    lines = path.read_text().splitlines()
    number_of_atoms = int(lines[0])
    values = np.array([
        [float(value) for value in line.split()[1:]]
        for line in lines[-number_of_atoms:]
    ])
    return {
        "mass": values[:, 3],
        "spin": values[:, 4:7],
        "mforce": values[:, 7:10],
        "spin_velocity": values[:, 10:13] * TIME_UNIT_CONVERSION,
    }

def _read_tspin_lattice(path):
    comments = [
        line for line in path.read_text().splitlines()
        if re.search(r'\bLattice="', line)
    ]
    values = re.search(r'Lattice="([^"]+)"', comments[-1]).group(1)
    return np.array([float(value) for value in values.split()])

def test_npt_tspin_composes_mttk_pressure_and_spin_integrators(tmp_path):
    initial_lattice = _read_tspin_lattice(FIXTURE / "model_large_box.xyz")
    initial_spin = np.array([
        [float(value) for value in line.split()[-3:]]
        for line in (FIXTURE / "model_large_box.xyz").read_text().splitlines()[2:]
    ])
    result = _prepare_tspin_case(
        tmp_path / "npt",
        "potential nep.txt\n"
        "ensemble npt_tspin temp 300 300 iso 0 0 tperiod 100 pperiod 1000 "
        "mass_factor 1.5 seed 2468\n"
        "time_step 0.1\n"
        "dump_xyz 1 state.xyz mass spin mforce spin_velocity\n"
        "run 1\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Integrate spins with TSPIN" in result.stdout
    assert "Use Nose-Hoover thermostat and Parrinello-Rahman barostat" in result.stdout

    actual = _read_tspin_frame(tmp_path / "npt" / "state.xyz")
    final_lattice = _read_tspin_lattice(tmp_path / "npt" / "state.xyz")
    assert np.max(np.abs(actual["spin"] - initial_spin)) > 1.0e-10
    assert np.all(np.isfinite(final_lattice))
    assert np.max(np.abs(final_lattice - initial_lattice)) > 0.0

def test_npt_tspin_long_elementwise_mass_factor(tmp_path):
    directory = tmp_path / "long_npt"
    result = _prepare_tspin_case(
        directory,
        "potential nep.txt\n"
        "ensemble npt_tspin temp 300 320 x 0 0 y 0 0 z 0 0 xy 0 0 xz 0 0 yz 0 0 "
        "tperiod 100 pperiod 1000 mass_factor Fe 1.5 Ge 0 seed 42\n"
        "time_step 0.1\n"
        "dump_xyz 1 state.xyz precision double mass spin mforce spin_velocity\n"
        "run 1\n",
        _base_model().replace("Fe ", "Ge ", 1))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Initialized TSPIN velocities with seed 42." in result.stdout

    initial = np.loadtxt(directory / "model.xyz", skiprows=2, usecols=(7, 8, 9))
    actual = _read_tspin_frame(directory / "state.xyz")
    np.testing.assert_array_equal(actual["spin"][0], initial[0])
    np.testing.assert_array_equal(actual["spin_velocity"][0], 0.0)
    assert np.max(np.abs(actual["spin"][1:] - initial[1:])) > 1.0e-10

def test_nvt_tspin_lattice_off_only_integrates_spins(tmp_path):
    lines = (FIXTURE / "model_large_box.xyz").read_text().splitlines()
    lines[1] = lines[1].replace(
        "Properties=species:S:1:pos:R:3:spin:R:3",
        "Properties=species:S:1:pos:R:3:vel:R:3:spin:R:3:group:I:1")
    initial_position = []
    initial_velocity = []
    initial_spin = []
    for index in range(2, len(lines)):
        fields = lines[index].split()
        velocity = [0.01 * index, -0.02 * index, 0.03 * index]
        initial_position.append([float(value) for value in fields[1:4]])
        initial_velocity.append(velocity)
        initial_spin.append([float(value) for value in fields[4:7]])
        lines[index] = " ".join(
            fields[:4] + [str(value) for value in velocity] + fields[4:] + ["0"])

    frames = []
    for index, fix in enumerate(("", "fix 0\n", "fix 0 x\n")):
        directory = tmp_path / str(index)
        result = _prepare_tspin_case(
            directory,
            f"potential nep.txt\n{fix}"
            "ensemble nvt_tspin 300 300 100 lattice off "
            "mass_factor 0.001 seed 2468\n"
            "time_step 0.01\n"
            "dump_xyz 5 state.xyz precision double velocity spin spin_velocity\n"
            "run 5\n",
            "\n".join(lines) + "\n")
        assert result.returncode == 0, result.stdout + result.stderr
        frames.append(np.loadtxt(directory / "state.xyz", skiprows=2, usecols=range(1, 13)))

    rows = frames[0]
    for frame in frames[1:]:
        np.testing.assert_array_equal(frame, rows)
    np.testing.assert_allclose(rows[:, 0:3], initial_position, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(rows[:, 3:6], initial_velocity, rtol=1e-14, atol=0.0)
    assert np.max(np.abs(rows[:, 6:9] - np.array(initial_spin))) > 1.0e-12

def test_tspin_keeps_nonmagnetic_elements_masked(tmp_path):
    directory = tmp_path / "potential_mask"
    directory.mkdir()
    (directory / "nep.txt").write_text(_spin_fixture_model())
    (directory / "model.xyz").write_text(
        '2\nLattice="16 0 0 0 16 0 0 0 16" '
        'Properties=species:S:1:pos:R:3:vel:R:3:spin:R:3:spin_vel:R:3 '
        'pbc="T T T"\n'
        'Fe 0 0 0 0 0 0 1 0.2 -0.1 0.08 -0.03 0.04\n'
        'Ge 3 0 0 0 0 0 0.4 -0.3 0.7 0.15 -0.05 0.1\n')
    (directory / "run.in").write_text(
        "potential nep.txt\n"
        "ensemble nvt_tspin 300 300 100 mass_factor 1.5 seed 97531\n"
        "time_step 0.1\n"
        "dump_xyz 1 state.xyz mass spin mforce spin_velocity\n"
        "run 1\n")
    result = subprocess.run(
        [str(GPUMD)], cwd=directory,
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr

    actual = _read_tspin_frame(directory / "state.xyz")
    initial_excluded_spin = np.array([0.4, -0.3, 0.7])
    assert np.max(np.abs(actual["mforce"][1])) <= 1.0e-12
    np.testing.assert_array_equal(actual["spin"][1], 0.0)
    np.testing.assert_array_equal(actual["spin_velocity"][1], 0.0)

@pytest.mark.slow
def test_tspin_short_temperature_statistics(tmp_path):
    result = _prepare_tspin_case(tmp_path / "thermal", "replicate 5 5 5\npotential nep.txt\n"
        "ensemble nvt_tspin 300 300 100 mass_factor 1.5 seed 314159\n"
        "time_step .1\ndump_xyz 10 trajectory.xyz mass spin spin_velocity\nrun 500\n")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = (tmp_path / "thermal/trajectory.xyz").read_text().splitlines()
    n = int(lines[0])
    temperatures = []
    for start in range(0, len(lines), n + 2):
        rows = np.array([[float(x) for x in line.split()[1:]] for line in lines[start+2:start+n+2]])
        kinetic = np.sum(rows[:, 3] * 1.5 * np.sum((rows[:, 7:10] * TIME_UNIT_CONVERSION)**2, axis=1))
        temperatures.append(kinetic / (3 * n * K_B))
    assert temperatures and np.isfinite(temperatures).all()
    assert 240 <= np.mean(temperatures) <= 360

def test_ordinary_nhc_keeps_spins_fixed(tmp_path):
    model = _base_model()
    initial = np.array([[float(x) for x in row.split()[7:10]] for row in model.splitlines()[2:]])
    result = _prepare_tspin_case(tmp_path / "fixed", "potential nep.txt\n"
        "ensemble nvt_nhc 300 300 100\ntime_step .1\n"
        "dump_xyz 10 state.xyz mass spin mforce\nrun 10\n", model)
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(_read_tspin_frame(tmp_path / "fixed/state.xyz")["spin"], initial)

def test_tspin_requires_spin_potential(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    shutil.copy(
        Path(__file__).parent / "fixtures" / "models" / "nep_C.txt",
        case / "nep.txt")
    shutil.copy(
        Path(__file__).parent / "fixtures" / "structures" / "C-nat16-rattled.xyz",
        case / "model.xyz")
    (case / "run.in").write_text(
        "potential nep.txt\n"
        "ensemble nvt_tspin 300 300 100\n"
        "run 1\n")
    result = subprocess.run(
        [str(GPUMD)], cwd=case,
        capture_output=True, text=True, check=False)
    assert result.returncode != 0


def _replace_spins(model_text, spins):
    lines = model_text.splitlines()
    for row, spin in enumerate(spins, start=2):
        fields = lines[row].split()
        fields[-3:] = [f"{value:.17g}" for value in spin]
        lines[row] = " ".join(fields)
    return "\n".join(lines) + "\n"

def _run_sib(case_dir, run_input, model_text=None):
    case_dir.mkdir()
    (case_dir / "nep.txt").write_text((FIXTURE / "c3l2s2_fege.nep").read_text().replace("spin_type Fe\n", "spin_type Fe Ge\n"))
    (case_dir / "model.xyz").write_text(model_text or _base_model())
    (case_dir / "run.in").write_text(run_input)
    return subprocess.run(
        [str(GPUMD)], cwd=case_dir,
        capture_output=True, text=True, check=False)

def _read_sib_frame(path):
    lines = path.read_text().splitlines()
    number_of_atoms = int(lines[0])
    values = np.array([
        [float(value) for value in line.split()[1:]]
        for line in lines[-number_of_atoms:]
    ])
    return {"spin": values[:, 4:7], "mforce": values[:, 7:10]}

def _evaluate_sib_force(case_dir, model_text):
    result = _run_sib(
        case_dir,
        "potential nep.txt\n"
        "ensemble nve\n"
        "time_step 0\n"
        "dump_xyz 1 state.xyz mass spin mforce\n"
        "run 1\n",
        model_text)
    assert result.returncode == 0, result.stdout + result.stderr
    return _read_sib_frame(case_dir / "state.xyz")

def _spin_cross(left, right):
    return np.cross(left, right)

def _spin_cayley(direction, omega):
    half = 0.5 * omega
    half_squared = np.sum(half * half, axis=1)[:, None]
    half_dot = np.sum(half * direction, axis=1)[:, None]
    return (
        (1.0 - half_squared) * direction
        + 2.0 * _spin_cross(half, direction)
        + 2.0 * half * half_dot
    ) / (1.0 + half_squared)

@pytest.mark.parametrize("field", [True], ids=["external-field"])
def test_sib_one_step_matches_two_field_cayley_oracle(tmp_path, field):
    model = _base_model()
    applied = np.array([12., -7., 31.]) * 5.7883818060e-5 if field else np.zeros(3)
    command = "add_mfield region 0 1 0 1 0 1 12 -7 31\n" if field else ""
    initial = _evaluate_sib_force(tmp_path / "initial", model)
    initial["mforce"] += applied
    magnitude = np.linalg.norm(initial["spin"], axis=1)[:, None]
    direction = initial["spin"] / magnitude
    alpha = 0.17
    gamma = 1200.0
    time_step_fs = 0.1
    drift = gamma * time_step_fs / 1000.0 / (1.0 + alpha * alpha)

    predictor_omega = drift * (
        initial["mforce"] + alpha * _spin_cross(direction, initial["mforce"]))
    predictor = _spin_cayley(direction, predictor_omega)
    midpoint_direction = 0.5 * (direction + predictor)
    midpoint_spin = magnitude * midpoint_direction
    midpoint = _evaluate_sib_force(
        tmp_path / "midpoint", _replace_spins(model, midpoint_spin))

    midpoint["mforce"] += applied
    corrector_omega = drift * (
        midpoint["mforce"]
        + alpha * _spin_cross(midpoint_direction, midpoint["mforce"]))
    expected_spin = magnitude * _spin_cayley(direction, corrector_omega)

    result = _run_sib(
        tmp_path / "sib",
        "potential nep.txt\n" + command +
        "ensemble nve_sib "
        f"alpha {alpha} gamma {gamma} stemp -1 seed 2468\n"
        f"time_step {time_step_fs}\n"
        "dump_xyz 1 state.xyz mass spin mforce\n"
        "run 1\n",
        model)
    assert result.returncode == 0, result.stdout + result.stderr
    actual = _read_sib_frame(tmp_path / "sib" / "state.xyz")
    np.testing.assert_allclose(actual["spin"], expected_spin, rtol=0.0, atol=3.0e-7)

    # The public output must be the corrected endpoint state, not the field
    # left over from the arithmetic midpoint evaluation.
    endpoint = _evaluate_sib_force(
        tmp_path / "endpoint", _replace_spins(model, actual["spin"]))
    np.testing.assert_allclose(
        actual["mforce"], endpoint["mforce"] + applied, rtol=0.0, atol=3.0e-6)
    np.testing.assert_allclose(
        np.linalg.norm(actual["spin"], axis=1), magnitude[:, 0],
        rtol=0.0, atol=3.0e-7)

def test_sib_noise_is_seeded_and_preserves_spin_magnitude(tmp_path):
    command = (
        "potential nep.txt\n"
        "ensemble nvt_sib 300 300 100 lattice off alpha 0.1 seed {seed}\n"
        "time_step 0.1\n"
        "dump_xyz 5 state.xyz mass spin mforce\n"
        "run 5\n")
    model = _base_model()
    initial_spin = np.array([
        [float(value) for value in line.split()[-3:]]
        for line in model.splitlines()[2:]
    ])
    frames = []
    for name, seed in (("same_a", 314159), ("same_b", 314159), ("different", 271828)):
        result = _run_sib(tmp_path / name, command.format(seed=seed), model)
        assert result.returncode == 0, result.stdout + result.stderr
        frames.append(_read_sib_frame(tmp_path / name / "state.xyz")["spin"])

    np.testing.assert_allclose(frames[0], frames[1], rtol=0.0, atol=0.0)
    assert np.max(np.abs(frames[0] - frames[2])) > 1.0e-8
    np.testing.assert_allclose(
        np.linalg.norm(frames[0], axis=1),
        np.linalg.norm(initial_spin, axis=1),
        rtol=0.0,
        atol=3.0e-7)


INITIAL = np.array([[1., .2, .3], [.4, -.3, .7], [0., 0., 0.], [.6, .1, -.4]])

FIELD = np.array([0., 0., 10000.]) * 5.7883818060e-5

def _run_glsd(root, name, spins, ensemble, steps, dt, onsite=True, field=True, model=None):
    if not GPUMD.is_file():
        pytest.skip("GPUMD executable is not built")
    case = root / name
    case.mkdir()
    (case / "nep.txt").write_text(model if model is not None else analytic_model(onsite))
    (case / "model.xyz").write_text(structure(spins.tolist()))
    (case / "run.in").write_text(
        "potential nep.txt\n" +
        ("add_mfield region 0 1 0 1 0 1 0 0 10000\n" if field else "") +
        f"ensemble {ensemble}\ntime_step {dt}\n"
        "dump_xyz 1 state.xyz precision double spin mforce potential\n"
        f"run {steps}\n")
    result = subprocess.run([str(GPUMD)], cwd=case, capture_output=True, text=True)
    (case / "run.log").write_text(result.stdout + result.stderr)
    return case, result

def test_glsd_pure_precession_preserves_norm_and_radial_energy(tmp_path):
    case, result = _run_glsd(tmp_path, "precession", INITIAL, "nve_glsd damping 0 gamma 3 stemp -1 midpoint_tol 1e-8 midpoint_max_iter 100", 200, 50)
    assert result.returncode == 0, result.stdout + result.stderr
    state = frame(case / "state.xyz")
    norm_error = float(np.max(np.abs(np.linalg.norm(state["spin"], axis=1) - np.linalg.norm(INITIAL, axis=1))))
    initial_energy = np.sum(np.tanh(.1 * np.sum(INITIAL**2, axis=1)) - INITIAL @ FIELD)
    energy_error = float(abs(np.sum(state["potential"]) - initial_energy))
    errors = {"norm_error": norm_error, "energy_error_eV": energy_error}
    (tmp_path / "conservation.json").write_text(json.dumps(errors, indent=2))
    print(errors)
    assert norm_error < 1e-11, errors
    # The ANN energy/field backend uses float descriptors.
    assert energy_error < 5e-7, errors

def test_glsd_dissipative_midpoint_converges_at_second_order(tmp_path):
    # Independent scalar ODE oracle: E=tanh(.1 r^2), dr/dt=-.4 r sech^2(.1 r^2).
    radii = np.linalg.norm(INITIAL, axis=1)
    h = 1e-4
    def drift(r):
        return -.4 * r / np.cosh(.1 * r*r)**2
    for _ in range(10000):
        a = drift(radii)
        b = drift(radii + .5*h*a)
        c = drift(radii + .5*h*b)
        d = drift(radii + h*c)
        radii += h/6 * (a + 2*b + 2*c + d)
    errors = []
    for dt in (40, 20, 10):
        case, result = _run_glsd(tmp_path, str(dt), INITIAL, f"nve_glsd {damping(2, 3)} gamma 3 stemp -1 midpoint_max_iter 100", 1000//dt, dt, field=False)
        assert result.returncode == 0, result.stdout + result.stderr
        state = frame(case / "state.xyz")
        errors.append(np.max(np.abs(np.linalg.norm(state["spin"], axis=1) - radii)))
        assert np.sum(state["potential"]) < np.sum(np.tanh(.1 * np.sum(INITIAL**2, axis=1)))
    assert all(3.5 < x/y < 4.5 for x, y in zip(errors, errors[1:])), errors

def test_glsd_nep_energy_error_decreases_with_timestep(tmp_path):
    model = REFERENCE_MODEL.read_text().replace("spin_type Fe\n", "spin_type Fe Ge\n")
    initial, result = _run_glsd(tmp_path, "initial", INITIAL, "nve", 1, 0, model=model)
    assert result.returncode == 0, result.stdout + result.stderr
    energy = np.sum(frame(initial / "state.xyz")["potential"])
    errors = []
    for dt in (2., 1., .5):
        case, result = _run_glsd(tmp_path, str(dt), INITIAL, "nve_glsd damping 0 gamma 300 stemp -1 midpoint_tol 1e-8 midpoint_max_iter 100", round(200/dt), dt, model=model)
        assert result.returncode == 0, result.stdout + result.stderr
        lines = (case / "state.xyz").read_text().splitlines()
        states = np.array([[list(map(float, row.split()[1:])) for row in lines[i+2:i+6]]
                           for i in range(0, len(lines), 6)])
        norms = np.linalg.norm(states[:, :, 3:6], axis=2)
        assert np.max(np.abs(norms - np.linalg.norm(INITIAL, axis=1))) < 1e-11
        errors.append(float(np.max(np.abs(states[:, :, -1].sum(axis=1) - energy))))
    (tmp_path / "energy-convergence.json").write_text(json.dumps({"dt_fs": [2., 1., .5], "max_energy_error_eV": errors}, indent=2))
    print("NEP energy errors:", errors)
    assert errors[0] > 2 * errors[1] and errors[1] > 2 * errors[2], errors

@pytest.mark.parametrize("options", ["midpoint_max_iter 0"])
def test_glsd_rejects_invalid_midpoint_controls(tmp_path, options):
    _, result = _run_glsd(tmp_path, "invalid", INITIAL, "nve_glsd damping 0 " + options, 1, .1)
    assert result.returncode != 0
    assert "Input Error" in result.stdout + result.stderr


@pytest.mark.parametrize("ensemble", ["nve_sib alpha 0", "nve_glsd damping 0"])
def test_spin_region_field_at_lattice_midpoint(tmp_path, ensemble):
    if not GPUMD.is_file():
        pytest.skip("GPUMD executable is not built")
    (tmp_path / "nep.txt").write_text(analytic_model(False))
    (tmp_path / "model.xyz").write_text(
        '4\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3:spin:R:3\n'
        'Fe  9.85 2 2  .02 0 0 1 0 .5\n'
        'Fe 10.15 4 2 -.02 0 0 1 0 .5\n'
        'Fe  9.95 6 2  .02 0 0 1 0 .5\n'
        'Fe 10.05 8 2 -.02 0 0 1 0 .5\n')
    (tmp_path / "run.in").write_text(
        "potential nep.txt\n"
        f"ensemble {ensemble} lattice on gamma 3 stemp -1\ntime_step 10\n"
        "add_mfield region 0.5 1 0 1 0 1 0 0 10000\n"
        "dump_xyz 1 state.xyz precision double force spin mforce potential\nrun 1\n")
    result = subprocess.run([str(GPUMD)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    state = frame(tmp_path / "state.xyz")
    x = np.array([9.85, 10.15, 9.95, 10.05])
    dx = np.array([.2, -.2, .2, -.2])
    midpoint_field = (x + .5 * dx >= 10)[:, None] * FIELD
    endpoint_field = (x + dx >= 10)[:, None] * FIELD
    expected = _spin_cayley(np.tile([1., 0., .5], (4, 1)), 3 * 10 / 1000 * midpoint_field)
    np.testing.assert_allclose(state["pos"][:, 0], x + dx, rtol=0, atol=1e-12)
    np.testing.assert_allclose(state["spin"], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(state["force"], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(state["mforce"], endpoint_field, rtol=0, atol=1e-12)
    np.testing.assert_allclose(state["potential"].ravel(), -(expected * endpoint_field).sum(axis=1),
                               rtol=0, atol=1e-12)


def test_spin_corrector_applies_mechanical_forces_once(tmp_path):
    if not GPUMD.is_file():
        pytest.skip("GPUMD executable is not built")
    (tmp_path / "nep.txt").write_text(analytic_model(False))
    (tmp_path / "model.xyz").write_text(
        '2\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:vel:R:3:spin:R:3:charge:R:1:group:I:1\n'
        'Fe 2 2 2  .02 0 0 1 0 0  1 0\n'
        'Fe 5 2 2 -.02 0 0 1 0 0 -1 0\n')
    (tmp_path / "stop.in").write_text("2 .001 10\n.25 .25\n.25 .25\n")
    (tmp_path / "run.in").write_text(
        "potential nep.txt\nensemble nve_sib alpha 0 gamma 3 stemp -1\n"
        "time_step .1\nelectron_stop stop.in\nadd_efield 0 0 0 0 .125\n"
        "add_spring ghost_atom 0 0 0 .01 0 couple 2 0 0 0 0\n"
        "dump_xyz 3 state.xyz precision double force\nrun 3\n")
    result = subprocess.run([str(GPUMD)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = [[-.25, .03, .125], [.25, .03, -.125]]
    np.testing.assert_allclose(frame(tmp_path / "state.xyz")["force"], expected, rtol=0, atol=1e-12)
    loss = re.search(r"Total electron stopping power loss = (\S+) eV", result.stdout)
    assert loss and float(loss[1]) == pytest.approx(2 * 3 * .1 * .02 * .25)


@pytest.mark.parametrize('ensemble, length', [
    pytest.param('nve_sib alpha 0 gamma 3 stemp -1 seed 731', 20, id='sib-large-box'),
    pytest.param('nve_glsd damping .01 gamma 3 stemp -1 seed 731', 8, id='glsd-small-box'),
])
def test_corrector_preserves_force_modifiers(tmp_path, ensemble, length):
    if not GPUMD.is_file():
        pytest.skip("GPUMD executable is not built")
    lines = structure().splitlines()
    lines[1] = lines[1].replace("20 0 0 0 20 0 0 0 20", f"{length} 0 0 0 {length} 0 0 0 {length}")
    lines[1] = lines[1].replace("spin_vel:R:3", "spin_vel:R:3:group:I:1")
    # Seed velocity initialization before Actions so their rand()-seeded streams match.
    lines[1] = lines[1].replace(":vel:R:3", "")
    lines[2:] = [" ".join(line.split()[:4] + line.split()[7:]) + " 0" for line in lines[2:]]
    model = "\n".join(lines) + "\n"

    def run(name, integrator, dt):
        case = tmp_path / name
        case.mkdir()
        (case / "nep.txt").write_text(analytic_model(False))
        (case / "model.xyz").write_text(model)
        (case / "bias.in").write_text(
            "output bias.out 1\ncv r distance atoms 0 1 pbc on\n"
            "bias spring harmonic arg r center 2 kappa 0.5\n")
        (case / "run.in").write_text(
            "potential nep.txt\nvelocity 1 seed 731\n"
            f"ensemble {integrator}\ntime_step {dt}\n"
            "enhanced_sampling bias.in\nadd_random_force .05\nadd_force 0 0 .02 -.01 .03\n"
            "add_mfield 0 0 4 -2 3\nadd_mfield region 0 1 0 1 0 1 8 -5 28\n"
            "dump_xyz 3 state.xyz precision double force potential spin mforce virial\nrun 3\n"
            "ensemble nve\ntime_step 0\n"
            "dump_xyz 1 cleared.xyz precision double force potential spin mforce virial\nrun 1\n")
        result = subprocess.run([str(GPUMD)], cwd=case, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        np.testing.assert_array_equal(np.loadtxt(case / "bias.out", usecols=0), [0, 1, 2, 3])
        state, cleared = frame(case / "state.xyz"), frame(case / "cleared.xyz")
        assert all(np.isfinite(value).all() for data in (state, cleared) for value in data.values())
        for key in ("force", "mforce", "potential", "virial"):
            np.testing.assert_allclose(cleared[key], 0, rtol=0, atol=1e-14)
        return state

    # NVE at dt=0 has the same three Action samples but no Spin corrector.
    reference = (run("reference", "nvt_nhc 300 300 1e8", .1)
                 if ensemble.startswith("nvt_") else run("reference", "nve", 0))
    actual = run("spin", ensemble, .1)
    np.testing.assert_allclose(actual["force"], reference["force"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual["force"].mean(axis=0), [.02, -.01, .03], rtol=0, atol=1e-12)
    assert np.max(np.abs(actual["force"] - [.02, -.01, .03])) > 1e-3
    field = np.array([12., -7., 31.]) * 5.7883818060e-5
    np.testing.assert_allclose(actual["mforce"], np.tile(field, (4, 1)), rtol=0, atol=1e-12)
    bias = reference["potential"].ravel() + reference["spin"] @ field
    assert np.min(bias) > 0 and np.max(np.abs(reference["virial"])) > .1
    np.testing.assert_allclose(actual["potential"].ravel(), bias - actual["spin"] @ field, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual["virial"], reference["virial"], rtol=0, atol=1e-12)
    assert np.max(np.abs(actual["spin"] - reference["spin"])) > 1e-12


@pytest.mark.parametrize('coupled, reference, axes', [
    ('aniso 0 0 couple xy', 'x 0 0 z 0 0', [2, 2, 2]),
    ('tri 0 0 couple xyz', 'aniso 0 0 xy 0 0', [0, 1, 2]),
    ('tri 0 0 couple xy', 'aniso 0 0 xy 0 0 xz 0 0', [0, 1, 2]),
])
def test_mttk_cell_degrees_of_freedom(tmp_path, gpumd_command, coupled, reference, axes):
    v = 0.005 * np.eye(3)[axes]
    model = (
        '6\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n'
        + ''.join(f'Ar {2 + 4 * i} 2 2 40 {x} {y} {z}\n'
                  for i, (x, y, z) in enumerate(np.vstack((v, -v)))))
    cells = []
    for name, pressure in [('coupled', coupled), ('reference', reference)]:
        case = tmp_path / name
        case.mkdir()
        (case / 'model.xyz').write_text(model)
        (case / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
        (case / 'run.in').write_text(
            POTENTIAL + f'time_step 1\nensemble nph_mttk {pressure} pperiod 200\n'
            'dump_thermo 1\nrun 20\n')
        subprocess.run([gpumd_command], cwd=case, check=True, timeout=60)
        cell = np.loadtxt(case / 'thermo.out')[:, 9:]
        assert cell.shape == (20, 9) and np.isfinite(cell).all()
        assert cell[-1, 8] > 30
        cells.append(cell)
    np.testing.assert_allclose(cells[0], cells[1], rtol=0, atol=1e-8)


def _mttk_pair(case, gpumd_command, ensemble, vx, vy, axis='z', steps=60):
    case.mkdir()
    (case / 'model.xyz').write_text(
        '2\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1\n'
        f'Ar 2 2 2 40 {vx} {vy} 0 0\nAr 10 2 2 40 {-vx} {-vy} 0 0\n')
    (case / 'potential.txt').write_text('lj 1 Ar\n1 1 2\n')
    (case / 'run.in').write_text(
        POTENTIAL + f'time_step 1\nfix 0 {axis}\nensemble {ensemble} pperiod 200\n'
        f'dump_xyz {steps} state.xyz precision double velocity\ndump_thermo {steps}\nrun {steps}\n')
    subprocess.run([gpumd_command], cwd=case, check=True, timeout=60)
    v = frame(case / 'state.xyz')['vel']
    thermo = np.loadtxt(case / 'thermo.out')
    assert np.isfinite(thermo).all()
    np.testing.assert_array_equal(v[:, 2], 0)
    temperature = 40 * TIME_UNIT_CONVERSION**2 * np.sum(v**2) / (4 * K_B)
    np.testing.assert_allclose(thermo[0], temperature, rtol=1e-10, atol=0)
    return v, thermo[9:].reshape(3, 3)


def test_mttk_shear_rotation(tmp_path, gpumd_command):
    ensemble = 'nph_mttk x 0 0 y 0 0 xy 0 0'
    u = .005
    a = u / np.sqrt(2)
    axis, _ = _mttk_pair(tmp_path / 'axis', gpumd_command, ensemble, u, 0)
    rotated, cell = _mttk_pair(tmp_path / 'rotated', gpumd_command, ensemble, a, a)
    assert abs(cell[0, 1]) > 1e-4
    ratio = np.sum(axis ** 2) / (2 * u ** 2)
    assert abs(ratio - 1) > 1e-4
    assert abs(np.sum(rotated ** 2) / (2 * u ** 2) - ratio) < 1e-7
    assert np.max(np.abs(rotated[:, 1] - rotated[:, 0])) / (np.sqrt(2) * u) < 1e-7


def test_mttk_fixed_axis_shear(tmp_path, gpumd_command):
    ensemble = 'nph_mttk xy 0.1 0.1'
    u = .005
    v, cell = _mttk_pair(tmp_path / 'fixed', gpumd_command, ensemble, u / 2, u, 'x', 1)
    ref, ref_cell = _mttk_pair(tmp_path / 'zero', gpumd_command, ensemble, 0, u, 'x', 1)
    assert min(abs(cell[0, 1]), abs(cell[1, 0])) > 1e-3
    np.testing.assert_array_equal(v[:, 0], 0)
    np.testing.assert_allclose(v[:, 1], [u, -u], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(v, ref)
    np.testing.assert_array_equal(cell, ref_cell)


def test_mttk_low_target(tmp_path, gpumd_command):
    v, _ = _mttk_pair(tmp_path / 'zero', gpumd_command, 'npt_mttk temp 0.5 0.5 iso 0 0', 0, 0)
    np.testing.assert_array_equal(v, 0)
    low, cell = _mttk_pair(tmp_path / 'low', gpumd_command, 'npt_mttk temp 0.5 1.5 iso 0 0', .0001, 0)
    high, reference = _mttk_pair(tmp_path / 'high', gpumd_command, 'npt_mttk temp 2 6 iso 0 0', .0002, 0)
    np.testing.assert_allclose(2 * low, high, rtol=1e-10, atol=0)
    np.testing.assert_allclose(cell, reference, rtol=0, atol=1e-8)


@pytest.mark.parametrize('ensemble, message', [
    ('nvt_mttk temp 300 300 couple xy', 'All coupled axes must be pressure controlled.'),
    ('nph_mttk x 0 0 couple xy', 'All coupled axes must be pressure controlled.'),
    ('nph_mttk x 0 1 z 0 2 couple xz', 'matching initial and final pressures'),
    ('nph_mttk y 1 0 z 2 0 couple yz', 'matching initial and final pressures'),
    ('nph_mttk iso 0 0 couple xy', 'Conflicting pressure coupling settings.'),
    ('nph_mttk couple xy iso 0 0', 'Conflicting pressure coupling settings.'),
])
def test_mttk_pressure_coupling_errors(tmp_path, gpumd_command, ensemble, message):
    run = MD_SETUP + f'ensemble {ensemble}\nrun 1\n'
    assert_rejected_input(tmp_path, gpumd_command, run, message, CU_INPUTS)
