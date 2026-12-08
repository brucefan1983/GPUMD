"""Differential replica-force tests, including a partially occupied batch.

The baseline creates one checkpoint. Every continuation starts with identical
coordinates, velocities, model parameters and thermostat RNG states. REMD's
own trajectory writer exposes per-atom force, energy and all nine virials.
"""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test_force_atom_count import force_binary
from test_nep_kspace_atom_count import prepare_kspace, prepare_nep
from test_replica import data_rows, metadata

pytestmark = pytest.mark.fast
TOL = dict(rtol=1e-4, atol=3e-5)  # Existing FP32 force regression tolerance.
WIDTHS = {'pos': 3, 'vel': 3, 'mass': 1, 'forces': 3, 'energy_atom': 1, 'virial': 9}


@pytest.fixture
def reference_binary(force_binary):
    binary = Path(os.environ.get('GPUMD_P5_BASELINE', force_binary)).resolve()
    assert binary.is_file(), f'GPUMD reference executable not found: {binary}'
    return binary


def run_replica(directory, binary, mode, options, steps, batch, solver=None, resume=False):
    final_temperature = 400 if mode == 'remd' else 300
    coupling = 100 if mode == 'remd' else '1e20'
    commands = ['potential nep.txt', 'time_step 0.1',
                f'ensemble nvt_bdp 300 {final_temperature} {coupling}',
                f'multi_replica {mode} {options}' + (f' resume {mode}' if resume else '')]
    if solver:
        commands.append(f'kspace {solver}')
    if mode == 'remd':
        # Replica dynamics has its own dump_xyz parser, not the ordinary MD parser.
        commands.append('dump_xyz -1 0 1 trajectory.xyz mass velocity force potential virial')
    commands.append(f'run {steps}')
    (directory / 'run.in').write_text('\n'.join(commands) + '\n')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = env.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    env['GPUMD_REPLICA_BATCH'] = str(batch)
    completed = subprocess.run([str(binary)], cwd=directory, env=env,
                               text=True, capture_output=True, timeout=180)
    log = completed.stdout + completed.stderr
    (directory / 'run.log').write_text(log)
    assert completed.returncode == 0, log
    if batch:
        assert 'batched integration: on' in log, log
        counts = re.findall(r'Batched integration: (\d+) advances, (\d+) steps\.', log)
        assert counts, log
        advances, actual_steps = map(int, counts[-1])
        assert advances > 0 and actual_steps == steps, counts
        return advances
    assert 'batched integration: off' in log, log
    return 0


def frames(path, n):
    with path.open() as stream:
        while line := stream.readline():
            assert int(line) == n, path
            header = dict(token.split('=', 1) for token in shlex.split(stream.readline()))
            rows = [stream.readline().split() for _ in range(n)]
            layout = header['Properties'].split(':')
            fields, offset = {}, 0
            for name, kind, width in zip(layout[::3], layout[1::3], layout[2::3]):
                width = int(width)
                data = [row[offset:offset + width] for row in rows]
                if kind == 'R':
                    fields[name] = np.asarray(data, dtype=float)
                    assert fields[name].shape == (n, width) and np.isfinite(fields[name]).all(), name
                    assert width == WIDTHS[name], name
                elif kind == 'S':
                    assert name == 'species' and width == 1
                    fields[name] = np.asarray(data)
                else:
                    raise AssertionError(f'Unexpected property {name}: {kind}')
                offset += width
            assert all(len(row) == offset for row in rows), path
            assert np.isfinite(np.asarray(header['Lattice'].split(), dtype=float)).all(), path
            yield header, fields


def compare_frame(actual, expected):
    ha, a = actual
    hb, b = expected
    assert a.keys() == b.keys()
    assert ha.keys() == hb.keys()
    for key in ha:
        if key == 'potential_energy':
            np.testing.assert_allclose(float(ha[key]), float(hb[key]), rtol=1e-6, atol=3e-5)
        else:
            assert ha[key] == hb[key], key
    for name in a:
        if name in ('species', 'mass'):
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        elif name in ('pos', 'vel'):
            np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1e-6, err_msg=name)
        else:
            np.testing.assert_allclose(a[name], b[name], **TOL, err_msg=name)


def compare_remd(actual, expected, n, replicas):
    a_thermo = np.loadtxt(actual / 'remd_thermo.out', ndmin=2)
    b_thermo = np.loadtxt(expected / 'remd_thermo.out', ndmin=2)
    assert a_thermo.shape == b_thermo.shape and a_thermo.shape[1] == 1 + 3 * replicas
    assert np.isfinite(a_thermo).all() and np.isfinite(b_thermo).all()
    np.testing.assert_array_equal(a_thermo[:, 0], b_thermo[:, 0])
    np.testing.assert_allclose(a_thermo, b_thermo, rtol=1e-6, atol=3e-5)
    for replica in range(replicas):
        name = f'trajectory_replica_{replica}.xyz'
        a_frames, b_frames = list(frames(actual / name, n)), list(frames(expected / name, n))
        assert len(a_frames) == len(b_frames) == 4
        assert [int(h['step']) for h, _ in a_frames] == [1, 2, 3, 4]
        for a_frame, b_frame in zip(a_frames, b_frames):
            compare_frame(a_frame, b_frame)
            for _, data in (a_frame, b_frame):
                assert np.max(np.abs(data['virial'])) > 1e-12
                assert np.linalg.norm(data['forces'][-1]) > 1e-12
        restart = f'remd_replica_{replica}_restart.xyz'
        compare_frame(next(frames(actual / restart, n)), next(frames(expected / restart, n)))
        # Check the final thermo energy independently against the atom energies.
        for data, thermo in ((a_frames[-1][1], a_thermo), (b_frames[-1][1], b_thermo)):
            np.testing.assert_allclose(data['energy_atom'].sum(), thermo[-1, 2 + 3 * replica],
                                       rtol=1e-6, atol=3e-5)
    a_meta, b_meta = metadata(actual, 'remd'), metadata(expected, 'remd')
    for key in ('completed_steps', 'exchange_count', 'replica_to_temperature',
                'temperature_to_replica', 'bdp_rng'):
        assert a_meta[key] == b_meta[key], key


def continue_from(start, directory, binary, mode, options, steps, batch, solver=None):
    shutil.copytree(start, directory)
    advances = run_replica(directory, binary, mode, options, steps, batch, solver, resume=True)
    return advances


def check_remd(tmp_path, reference, candidate, prepare, small, solver=None):
    start = tmp_path / 'checkpoint'
    start.mkdir()
    n, _ = prepare(start)
    assert n == 65
    replicas = 3 if solver is None else 2
    # Keep exchange decisions outside these short continuations; the existing
    # REMD exchange regression tests cover acceptance and mapping separately.
    options = f'replicas {replicas} exchange 1000 temp 300 400'
    run_replica(start, reference, 'remd', options, 1, 0, solver)
    ref = tmp_path / 'baseline_slot'
    got = tmp_path / 'candidate_slot'
    continue_from(start, ref, reference, 'remd', options, 3, 0, solver)
    continue_from(start, got, candidate, 'remd', options, 3, 0, solver)
    compare_remd(got, ref, n, replicas)
    if not small and solver is None:
        ref_batch, got_batch = tmp_path / 'baseline_batch', tmp_path / 'candidate_batch'
        continue_from(start, ref_batch, reference, 'remd', options, 3, 1)
        continue_from(start, got_batch, candidate, 'remd', options, 3, 1)
        compare_remd(ref_batch, ref, n, replicas)
        compare_remd(got_batch, ref_batch, n, replicas)
        compare_remd(got_batch, got, n, replicas)


@pytest.mark.parametrize('small', [True, False], ids=['small', 'large_batch'])
def test_remd_nep_atom_count(tmp_path, reference_binary, force_binary, small):
    check_remd(tmp_path, reference_binary, force_binary,
               lambda d: prepare_nep(d, small), small)


@pytest.mark.parametrize('model', ['qnep1', 'qnep2', 'qnep3'])
@pytest.mark.parametrize('small', [True, False], ids=['small', 'large'])
@pytest.mark.parametrize('solver', ['ewald', 'pppm 0.6'], ids=['ewald', 'pppm'])
def test_charge_replica_atom_count(tmp_path, reference_binary, force_binary, model, small, solver):
    # qNEP is evaluated concurrently on two independent streams, not batched.
    # Replica PPPM supplies the average reciprocal-space virial; compare its
    # atomic distribution only to the same replica implementation in the baseline.
    check_remd(tmp_path, reference_binary, force_binary,
               lambda d: prepare_kspace(d, model, small, solver), small, solver)


def check_prd_state(directory, phase, clock, quiet_steps):
    state = metadata(directory, 'prd')
    assert state['phase'] == phase and int(state['clock']) == clock
    assert int(state['correlation_quiet_steps']) == quiet_steps
    assert int(state['event_number']) == 0
    assert not data_rows(directory / 'prd_events.out')
    return state


def test_prd_partial_batch_atom_count(tmp_path, reference_binary, force_binary):
    start = tmp_path / 'checkpoint'
    start.mkdir()
    n, _ = prepare_nep(start, False)
    assert n == 65
    # The loose quench tolerance and generous distance deliberately keep this
    # short count/layout test in one basin; this is not a PRD kinetics benchmark.
    options = 'replicas 3 event 2 dephase 0 correlate 3 distance 2 quench 10000 20'
    run_replica(start, reference_binary, 'prd', options, 1, 0)
    check_prd_state(start, 'correlation', 1, 1)
    ref, got_slot = tmp_path / 'baseline_slot', tmp_path / 'candidate_slot'
    ref_batch, got_batch = tmp_path / 'baseline_batch', tmp_path / 'candidate_batch'
    for directory, binary, batch in ((ref, reference_binary, 0), (got_slot, force_binary, 0),
                                     (ref_batch, reference_binary, 1), (got_batch, force_binary, 1)):
        advances = continue_from(start, directory, binary, 'prd', options, 3, batch)
        # Two serial correlation steps with one active replica, then a single
        # parallel step with all three. Both batches run in the same workspace:
        # active SoA stride 65 -> 195, allocated capacity 195 throughout.
        assert advances == (2 if batch else 0)
        check_prd_state(directory, 'parallel', 6, 0)
    expected_state = metadata(ref, 'prd')
    for directory in (got_slot, ref_batch, got_batch):
        assert metadata(directory, 'prd') == expected_state
        for name in ('prd_basin_restart.xyz', *(f'prd_replica_{i}_restart.xyz' for i in range(3))):
            compare_frame(next(frames(directory / name, n)), next(frames(ref / name, n)))
    # Nonzero changes in the active replica guard against a trivial frozen test.
    _, initial = next(frames(start / 'prd_replica_0_restart.xyz', n))
    _, final = next(frames(got_batch / 'prd_replica_0_restart.xyz', n))
    assert np.max(np.abs(initial['pos'] - final['pos'])) > 1e-8
