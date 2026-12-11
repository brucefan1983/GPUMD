"""Slab electrostatics through the public NEP and GPUMD interfaces."""

import shlex
import subprocess

import numpy as np
import pytest

from test_qnep_slab import MODELS, POSITIONS, SPECIES, write_model

pytestmark = pytest.mark.fast


def md(directory, command, model, fixed, cell, pos, pbc, kspace, extra='', error=None,
       ensemble='nve'):
    directory.mkdir()
    write_model(directory, model, fixed)
    lattice = ' '.join(f'{v:.17g}' for v in cell.ravel())
    atoms = ''.join(f'{s} ' + ' '.join(f'{v:.17g}' for v in r) + '\n'
                    for s, r in zip(SPECIES * (len(pos)//len(SPECIES)), pos))
    (directory / 'model.xyz').write_text(
        f'{len(pos)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="{pbc}"\n' + atoms)
    (directory / 'run.in').write_text(
        f'potential nep.txt\nkspace {kspace}\nvelocity 1\nensemble {ensemble}\ntime_step 0\n'
        'dump_xyz 1 result.xyz force potential charge virial precision double\n' + extra + 'run 1\n')
    run = subprocess.run([command], cwd=directory, capture_output=True, text=True, timeout=300)
    if error is not None:
        assert run.returncode != 0 and error in run.stderr, run.stdout + run.stderr
        return
    assert run.returncode == 0, run.stdout + run.stderr
    lines = (directory / 'result.xyz').read_text().splitlines()
    assert int(lines[0]) == len(pos)
    fields = dict(token.split('=', 1) for token in shlex.split(lines[1]))
    assert fields['pbc'] == pbc
    data = np.array([list(map(float, row.split()[1:])) for row in lines[2:2+len(pos)]])
    assert fields['Properties'] == 'species:S:1:pos:R:3:charge:R:1:forces:R:3:energy_atom:R:1:virial:R:9'
    assert data.shape == (len(pos), 17)
    assert np.isfinite(data).all()
    # GPUMD prints the charge-neutralized charge and the full atomic virial tensor.
    return data[:, 7].sum(), data[:, 4:7], data[:, 8:17].sum(axis=0).reshape(3, 3), data[:, 3]


def geometry(large=False):
    c, s = np.cos(0.19), np.sin(0.19)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cell = np.array([[9.7, 0, 0], [2.3, 10.3, 0], [0, 0, 29.3]]) @ rotation.T
    pos = POSITIONS @ rotation.T
    if large:
        pos = np.concatenate([pos + i*cell[0] + j*cell[1] for i in range(2) for j in range(2)])
        cell[:2] *= 2
    return cell, pos


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('kspace', ['ewald', 'pppm 0.4'])
def test_md_slab_fixed_charge(tmp_path, gpumd_command, model, kspace):
    # Exercise the existing small-cell path with a skew cell.
    cell, pos = geometry()
    a = md(tmp_path/'periodic', gpumd_command, model, True, cell, pos, 'T T T', kspace)
    b = md(tmp_path/'slab', gpumd_command, model, True, cell, pos, 'T T F', kspace)
    np.testing.assert_allclose(a[3], b[3], atol=2e-6, rtol=0)
    q = b[3] - b[3].mean()
    m = q @ (pos[:, 2] - pos[:, 2].mean())
    factor = 2*np.pi*14.399645/abs(np.linalg.det(cell))
    e = factor*m*m
    f = np.zeros_like(pos)
    f[:, 2] = -2*factor*m*q
    assert e > 0.01
    assert b[0] - a[0] == pytest.approx(e, abs=1e-4, rel=5e-4)
    np.testing.assert_allclose(b[1]-a[1], f, atol=4e-4, rtol=5e-4)
    np.testing.assert_allclose(b[2]-a[2], np.diag([e, e, -e]), atol=1e-3, rtol=5e-4)


@pytest.mark.parametrize('model', MODELS)
def test_md_slab_matches_training(tmp_path, gpumd_command, nep_command, model):
    # The repeated in-plane cell uses the large-cell MD path.
    cell, pos = geometry(True)
    d = tmp_path/'prediction'
    d.mkdir()
    write_model(d, model, False)
    lattice = ' '.join(f'{v:.17g}' for v in cell.ravel())
    atoms = ''.join(f'{s} ' + ' '.join(f'{v:.17g}' for v in r) + ' 0 0 0\n'
                    for s, r in zip(SPECIES * (len(pos)//len(SPECIES)), pos))
    (d/'train.xyz').write_text(
        f'{len(pos)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3:force:R:3 '
        'energy=0 virial="0 0 0 0 0 0 0 0 0" pbc="T T F" charge=0\n' + atoms)
    run = subprocess.run([nep_command], cwd=d, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    n = len(pos)
    e = np.loadtxt(d/'energy_train.out', ndmin=2)[0, 0]
    f = np.loadtxt(d/'force_train.out', ndmin=2)[:, :3]
    w = np.loadtxt(d/'virial_train.out', ndmin=2)[0, :6]
    q = np.loadtxt(d/'charge_train.out')
    for kspace in ('ewald', 'pppm 0.4'):
        got = md(tmp_path/kspace.split()[0], gpumd_command, model, False, cell, pos, 'T T F', kspace)
        ew = kspace == 'ewald'
        assert got[0]/n == pytest.approx(e, abs=2e-4 if ew else 2e-3, rel=1e-4)
        np.testing.assert_allclose(got[1], f, atol=6e-4 if ew else 5e-3, rtol=2e-4 if ew else 1e-2)
        m = got[2]/n
        np.testing.assert_allclose([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[1, 2], m[2, 0]],
                                   w, atol=1e-3 if ew else 5e-3, rtol=1e-3 if ew else 1e-2)
        np.testing.assert_allclose(got[3], q-q.mean(), atol=4e-5, rtol=0)


@pytest.mark.parametrize('case,error', [
    ('tilt', 'Slab requires in-plane a and b vectors'),
    ('outside', 'atoms must lie within 0 <= z < Lz'),
    ('gap', 'Slab vacuum gap must exceed'),
    ('pbc', 'qNEP MD supports only'),
    ('heat', 'qNEP slab electrostatics does not support compute_hac'),
])
def test_md_invalid_slab(tmp_path, gpumd_command, case, error):
    cell = np.diag([9.7, 10.3, 29.3])
    pos = POSITIONS.copy()
    pbc, extra = 'T T F', ''
    if case == 'tilt':
        cell[0, 2] = 0.2
    elif case == 'outside':
        pos[0, 2] = -1
    elif case == 'gap':
        cell[2, 2], pos[0, 2] = 13, 2
    elif case == 'pbc':
        pbc = 'T F T'
    elif case == 'heat':
        extra = 'compute_hac 1 1 1\n'
    ensemble = 'nvt_ber 1 1 100' if case == 'heat' else 'nve'
    md(tmp_path/'invalid', gpumd_command, 'qnep3', False, cell, pos, pbc, 'pppm 0.4', extra, error,
       ensemble=ensemble)
