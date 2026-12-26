"""Frozen numerical references for interatomic potential calculations.

Uses nep_BaZrO3.txt against the file-backed bulk_BaZrO3 structure (conftest.py's
make_bulk_bazro3); a TNEP susceptibility counterpart for BaZrO3 does exist
(tnep-BaZrO3-susceptibility.txt) and is exercised directly in test_io_tnep_commands.py, just not
through this file's golden-comparison path. Golden reference arrays (energy, forces, stress) are
frozen in fixtures/golden/ and regenerated only via --update-golden; never overwritten silently
on failure. Uses conftest.py's compare_or_update_golden, shared with test_io_tnep_commands.py.

Stress is included alongside energy/forces since GPUNEP already computes it as part of the same
calculation (calorine's GPUNEP reads energy/forces/stress together from thermo.out in one pass,
see calorine/calculators/gpunep.py).

test_bec_regression compares Born effective charges with separate frozen references
for Ewald and PPPM. It selects each kspace method explicitly, bypassing
make_gpunep's Ewald default. test_kspace_consistency.py separately compares the
two methods with each other.
"""
import os
import shutil
import subprocess
import numpy as np
from spin_fixtures import FIXTURE
from spin_force_helpers import GPUMD as SPIN_GPUMD, run_case
import pytest
from calorine.calculators import GPUNEP

from conftest import MODELS_DIR, TOLERANCES, compare_or_update_golden, make_bulk_bazro3, \
    make_bulk_perovskite, make_gpunep
from input_validation_helpers import REPO_ROOT
from tests.common.runtime import resolve_device_environment

pytestmark = pytest.mark.fast


def test_bulk_bazro3_regression(update_golden, gpumd_command):
    atoms = make_bulk_bazro3()
    atoms.calc = make_gpunep(MODELS_DIR / 'nep_BaZrO3.txt', gpumd_command, 'nep')
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    compare_or_update_golden(
        'bulk_bazro3', {'energy': energy, 'forces': forces, 'stress': stress},
        {'energy': TOLERANCES['energy'], 'forces': TOLERANCES['force'],
         'stress': TOLERANCES['virial']}, update_golden)


@pytest.mark.parametrize('kspace', ['ewald', 'pppm'])
def test_bec_regression(update_golden, gpumd_command, kspace):
    atoms = make_bulk_perovskite()
    calc = GPUNEP(str(MODELS_DIR / 'qnep_mode1_BaTiO3.txt'), command=gpumd_command)
    calc.single_point_parameters = calc.single_point_parameters + [('kspace', kspace)]
    atoms.calc = calc
    bec = calc.get_born_effective_charges(atoms)
    compare_or_update_golden(
        f'bec_bulk_perovskite_qnep_mode1_{kspace}', {'bec': bec}, TOLERANCES['bec'], update_golden)


@pytest.mark.parametrize('model_name, geometry', [
    ('c3l2s2', 'large'), ('c3l2s2', 'triclinic'), ('c2l4s4', 'large'),
])
def test_spin_nep_reference(tmp_path, gpumd_command, model_name, geometry):
    """Use frozen independent FP64 energy, force, magnetic force and virial data."""
    from spin_fixtures import load_fixture
    from spin_force_helpers import max_error, run_case
    from spin_training_helpers import flatten

    model, reference = load_fixture(model_name)
    case = reference['cases'][geometry]
    actual = run_case(tmp_path, 'md', case, model)
    for field in ('energy', 'potential', 'force', 'mforce', 'virial'):
        scale = max(abs(value) for value in flatten(case[field]))
        error = max_error(actual[field], case[field])
        assert error < 5e-5 + 3e-5 * scale, (field, error, scale)


@pytest.mark.skipif(not SPIN_GPUMD.is_file(), reason="GPUMD executable not built")
@pytest.mark.parametrize("pbc,width", [("T T F", 5)])
def test_spin_free_boundaries(tmp_path, monkeypatch, pbc, width):
    model = (FIXTURE / "c3l2s2_fege.nep").read_text()
    lengths = np.array([96, width, 20])
    case = dict(types=["Fe"] * 4, positions=[[47, 1, 1], [49, 2, 1],
                                             [47, 1, 19], [49, 2, 19]],
                spins=[[1, .2, 0], [.4, -.3, .7], [-.2, .8, .5], [.6, .1, -.4]],
                cell=np.diag(lengths).ravel(), pbc=pbc)
    got = run_case(tmp_path, "free", case, model)

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices[0])
    case["pbc"] = "T T T"
    periodic = run_case(tmp_path, "periodic", case, model)
    vacuum = [20 if flag == "F" else 0 for flag in pbc.split()]
    case["cell"] = np.diag(lengths + vacuum).ravel()
    reference = run_case(tmp_path, "vacuum", case, model)
    assert np.max(np.abs(np.subtract(periodic["force"], reference["force"]))) > 5e-5
    for key in ("potential", "force", "mforce", "atom_virial"):
        np.testing.assert_allclose(got[key], reference[key], rtol=1e-5, atol=5e-6)


def _run_neighbors(path, command, potential):
    (path / 'run.in').write_text(
        potential + 'velocity 300 seed 42\ntime_step 0\nensemble nve\n'
        'dump_xyz 1 state.xyz force potential virial precision double\nrun 1\n')
    return subprocess.run(
        [command], cwd=path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)})


def test_nnap_neighbor_limits(tmp_path, gpumd_command):
    shutil.copyfile(REPO_ROOT / 'potentials/nnap/Cu.json', tmp_path / 'Cu.json')
    (tmp_path / 'model.xyz').write_text(
        '4\nLattice="3.4 0 0 0 3.4 0 0 0 3.4" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        'Cu 0 0 0\nCu 0 1.7 1.7\nCu 1.7 0 1.7\nCu 1.7 1.7 0\n')
    for setting in ('nn_max 0', 'nn_max 160', '', 'nn_max 200'):
        (tmp_path / 'nnap.txt').write_text(f'nnap 1 Cu\n{setting}\n')
        result = _run_neighbors(tmp_path, gpumd_command,
                                'replicate 8 8 8\npotential nnap.txt Cu.json\n')
        if 'illegal potential model.' in result.stderr:
            pytest.skip('NNAP support is disabled')
        if setting in ('', 'nn_max 200'):
            assert result.returncode == 0, result.stderr
            values = np.loadtxt(tmp_path / 'state.xyz', skiprows=2, usecols=range(4, 17))
            assert values.shape == (2048, 13) and np.isfinite(values).all()
            (tmp_path / 'state.xyz').unlink()
        else:
            assert result.returncode == 1 and 'Input Error:' in result.stderr, result.stderr
            expected = 'nn_max' if setting == 'nn_max 0' else 'Required 224, capacity 200'
            assert expected in result.stderr, result.stderr


@pytest.mark.parametrize('qeq, limit', [
    (1, 'max_nbrs'), (0, 'max_bonds'), (1, 'max_bonds'),
    (0, 'max_hbonds'), (1, 'max_hbonds'),
])
def test_reaxff_neighbor_limits(tmp_path, gpumd_command, qeq, limit):
    general = [1] * 39
    general[11:13] = [0, 4]
    general[28] = 6
    field = 'H-O neighbor test\n39\n' + ''.join(f'{v}\n' for v in general)
    field += ('2\n\n\n\nH 1 1 1 2 0.1 1 0 1\n6 1 1 1 0 1 20 1\n'
              '0 1 0 1 1 1 1\n1 1 0 1 1 0 0 0\n'
              'O 1 2 16 2 0.1 1 0 6\n6 1 2 1 0 2 20 2\n'
              '0 1 0 1 1 1 1\n1 1 0 2 1 0 0 0\n'
              '1\n\n1 2 1 0 0 -1 0 0 0 0\n1 0 0 0 -1 2 0\n'
              '0\n0\n0\n1\n2 1 2 1 1 1 1\n')
    cutoffs = 'nonb_cut 1\nhbond_cut 0' if limit == 'max_bonds' else 'nonb_cut 4\nhbond_cut 2'
    outputs = []
    for capacity in (1, 2, 3):
        path = tmp_path / str(capacity)
        path.mkdir()
        (path / 'model.xyz').write_text(
            '3\nLattice="32 0 0 0 32 0 0 0 32" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            'H 10 10 10\nO 11 10 10\nO 10 11 10\n')
        (path / 'ffield.reax').write_text(field)
        (path / 'reaxff.txt').write_text(
            f'reaxff 2 H O\nffield ffield.reax\nprecision double\nqeq {qeq}\nqeq_check_freq 1\n'
            f'bond_cut 1\n{cutoffs}\n{limit} {capacity}\n')
        result = _run_neighbors(path, gpumd_command, 'potential reaxff.txt\n')
        if capacity == 1:
            assert result.returncode == 1 and limit in result.stderr, result.stderr
            assert not (path / 'state.xyz').is_file() or not (path / 'state.xyz').stat().st_size
        else:
            assert result.returncode == 0, result.stderr
            values = np.loadtxt(path / 'state.xyz', skiprows=2, usecols=range(4, 17))
            assert values.shape == (3, 13) and np.isfinite(values).all()
            outputs.append(values)
    np.testing.assert_allclose(*outputs, rtol=1e-10, atol=1e-10)
