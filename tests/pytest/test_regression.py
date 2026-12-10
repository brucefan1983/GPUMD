"""Golden-file regression tests for a small number of full-size, realistic systems.

Uses nep_BaZrO3.txt against the file-backed bulk_BaZrO3 structure (conftest.py's
make_bulk_bazro3); a TNEP susceptibility counterpart for BaZrO3 does exist
(tnep-BaZrO3-susceptibility.txt) and is exercised directly in test_io_tnep_commands.py, just not
through this file's golden-comparison path. Golden reference arrays (energy, forces, stress) are
frozen in fixtures/golden/ and regenerated only via --update-golden; never overwritten silently
on failure. Uses conftest.py's compare_or_update_golden, shared with test_io_tnep_commands.py.

Stress is included alongside energy/forces since GPUNEP already computes it as part of the same
calculation (calorine's GPUNEP reads energy/forces/stress together from thermo.out in one pass,
see calorine/calculators/gpunep.py) -- this is the only place in the suite TOLERANCES['virial']
is exercised.

test_bec_regression compares Born effective charges with separate frozen references
for Ewald and PPPM. It selects each kspace method explicitly, bypassing
make_gpunep's Ewald default. test_kspace_consistency.py separately compares the
two methods with each other.
"""
import os
import numpy as np
from spin_fixtures import FIXTURE
from spin_force_helpers import GPUMD as SPIN_GPUMD, run_case
import pytest
from calorine.calculators import GPUNEP

from conftest import MODELS_DIR, TOLERANCES, compare_or_update_golden, make_bulk_bazro3, \
    make_bulk_perovskite, make_gpunep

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
    # Pairs straddle the x partition and sit on opposite z faces (18 A apart, 2 A via PBC).
    case = dict(types=["Fe"] * 4, positions=[[47, 1, 1], [49, 2, 1],
                                             [47, 1, 19], [49, 2, 19]],
                spins=[[1, .2, 0], [.4, -.3, .7], [-.2, .8, .5], [.6, .1, -.4]],
                cell=np.diag(lengths).ravel(), pbc=pbc)
    got = run_case(tmp_path, "free", case, model)

    # Use a single GPU for both controls even when the open cell runs on multiple GPUs.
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
