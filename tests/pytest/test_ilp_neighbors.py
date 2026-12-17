"""SW and ILP cutoff crossings during reuse of a buffered neighbor list."""

import os
import shutil
import subprocess

import numpy as np
import pytest

from input_validation_helpers import REPO_ROOT
from tests.common.post_checks import read_extxyz
from tests.common.runtime import resolve_device_environment


def _run(path, gpumd_command, positions, dt, steps):
    path.mkdir()
    potentials = REPO_ROOT / 'potentials/hybrid_sw_ilp'
    shutil.copyfile(potentials / 'sw_ilp_mos2_ILP_oywg_2018.txt', path / 'ilp.txt')
    shutil.copyfile(potentials / 'sw_ilp_mos2_SW_jjw_2018.txt', path / 'sw.txt')
    xyz = [' '.join(map(str, row)) for row in positions]
    (path / 'model.xyz').write_text(
        '4\nLattice="40 0 0 0 40 0 0 0 40" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:group:I:2:vel:R:3\n'
        f'Mo {xyz[0]} 0 0 0.01 0 0\nS {xyz[1]} 0 1 -0.01 0 0\n'
        f'Mo {xyz[2]} 0 0 0 0 0.015\nS {xyz[3]} 1 2 0 0 -0.015\n')
    (path / 'run.in').write_text(
        f'potential ilp.txt sw.txt\ntime_step {dt}\nensemble nve\n'
        f'dump_xyz 1 state.xyz precision double force\nrun {steps}\n')
    result = subprocess.run(
        [gpumd_command], cwd=path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    frames = read_extxyz(path / 'state.xyz')
    assert len(frames) == steps
    return [frame['arrays'] for frame in frames]


@pytest.mark.fast
def test_ilp_tmd_sw_cutoff_crossing(tmp_path, gpumd_command):
    initial = [[5, 5, 10], [8.21, 5, 10], [5, 24, 10], [5, 24, 26.08]]
    frames = _run(tmp_path / 'md', gpumd_command, initial, 2, 8)
    positions = np.array([frame['pos'] for frame in frames])
    forces = np.array([frame['forces'] for frame in frames])
    assert np.isfinite(forces).all()
    assert np.max(np.linalg.norm(positions - initial, axis=2)) < 0.5
    for i, axis, cutoff in ((0, 0, 2.523 * 1.252), (2, 2, 16.0)):
        distance = np.linalg.norm(positions[:, i + 1] - positions[:, i], axis=1)
        assert distance[0] > cutoff and np.all(distance[1:] < cutoff)
        assert forces[0, i, axis] == 0 and abs(forces[-1, i, axis]) > 1e-10
    for step, frame in enumerate(frames, start=1):
        fresh = _run(tmp_path / f'fresh-{step}', gpumd_command, frame['pos'], 0, 1)
        np.testing.assert_allclose(frame['forces'], fresh[0]['forces'], rtol=1e-10, atol=1e-12)
