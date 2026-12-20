import shutil
import subprocess

import numpy as np
import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL
from tests.common.post_checks import read_extxyz

K_B = 8.617343e-5


@pytest.mark.fast
def test_dump_cg_instantaneous_frames(tmp_path, gpumd_command):
    temperature2 = 500
    shutil.copyfile(CU_INPUTS['potential.txt'], tmp_path / 'potential.txt')
    (tmp_path / 'model.xyz').write_text(
        '4\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1:group:I:2\n'
        'Cu 1.2 5.0 5.0 62 0 0\n'
        'Cu 1.3 7.5 5.2 64 0 1\n'
        'Cu 28.8 5.1 5.1 66 1 0\n'
        'Cu 28.7 7.6 5.8 68 1 1\n'
    )
    (tmp_path / 'bead_name.txt').write_text('A\nB\nA\nB\n')
    (tmp_path / 'run.in').write_text(
        POTENTIAL + 'velocity 300 seed 20260916\ntime_step 0.5\n'
        f'ensemble nvt_ber 300 {temperature2} 100\n'
        'dump_cg 2 1\n'
        'dump_xyz 1 aa.xyz precision double mass force potential virial\n'
        'run 7\n'
    )
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    atoms = read_extxyz(tmp_path / 'aa.xyz')
    beads = read_extxyz(tmp_path / 'train.xyz')
    assert len(atoms) == 7
    assert len(beads) == 3
    assert not (tmp_path / 'rdf_cg.out').exists()

    for frame, cg in zip(atoms[1::2], beads):
        assert cg['natoms'] == 2
        assert cg['fields']['Properties'] == 'species:S:1:pos:R:3:forces:R:3'
        assert cg['fields']['pbc'] == frame['fields']['pbc']
        lattice = np.fromstring(frame['fields']['Lattice'], sep=' ')
        np.testing.assert_array_equal(np.fromstring(cg['fields']['Lattice'], sep=' '), lattice)
        np.testing.assert_array_equal(cg['arrays']['species'], ['A', 'B'])
        aa = frame['arrays']
        pos = aa['pos'].copy()
        pos[2:, 0] -= lattice[0]
        for b, indices in enumerate(([0, 2], [1, 3])):
            center = np.average(pos[indices], axis=0, weights=aa['mass'][indices])
            force = aa['forces'][indices].sum(axis=0)
            np.testing.assert_allclose(cg['arrays']['pos'][b], center, rtol=0, atol=1e-8)
            np.testing.assert_allclose(cg['arrays']['forces'][b], force, rtol=0, atol=1e-8)

        assert float(cg['fields']['energy']) == pytest.approx(aa['energy_atom'].sum(), abs=1e-8)
        virial = aa['virial'].sum(axis=0).reshape(3, 3)
        expected = np.triu(virial) + np.triu(virial, 1).T
        expected += np.eye(3) * (frame['natoms'] - cg['natoms']) * K_B * temperature2
        actual = np.fromstring(cg['fields']['virial'], sep=' ').reshape(3, 3)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
