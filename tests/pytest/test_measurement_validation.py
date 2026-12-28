"""Check measurement options and sampling through the GPUMD executable."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from input_validation_helpers import CU_INPUTS, POTENTIAL, assert_rejected_input
from tests.common.runtime import resolve_device_environment


# MSD option checks that must reach an actual run use the original seeded setup.
MSD_RUN_PREFIX = POTENTIAL + 'velocity 300 seed 20260918\n\nensemble nve\n'


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'replicate 3 3 3\n'
            'potential potential.txt\n'
            'velocity 300 seed 20260920\n'
            'time_step 0.1\n'
            '\n'
            'ensemble nvt_ber 300 300 10\n'
            'compute_hnemdec 2147483647 1 0.00001 0 0\n'
            'run 1\n',
            'compute for HNEMDEC should be an integer between 0 and number_of_types.',
            id='hnemdec_invalid_type',
        ),
        pytest.param(
            'compute_extrapolation nep_file\n' + POTENTIAL,
            'Missing value for nep_file keyword.',
            id='parsing_dangling_extrapolation_nep_file',
        ),
        pytest.param(
            'dump_dipole 0 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_dipole_zero',
        ),
        pytest.param(
            'dump_dipole -1 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_dipole_negative',
        ),
        pytest.param(
            'dump_polarizability 0 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_polarizability_zero',
        ),
        pytest.param(
            'dump_polarizability -1 dummy_nep.txt\n' + POTENTIAL,
            'dump interval should be positive.',
            id='parsing_dump_polarizability_negative',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt check_interval 0\n' + POTENTIAL,
            'check_interval should be positive.',
            id='parsing_extrapolation_check_zero',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt check_interval -1\n' + POTENTIAL,
            'check_interval should be positive.',
            id='parsing_extrapolation_check_negative',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt dump_interval 0\n' + POTENTIAL,
            'dump_interval should be positive.',
            id='parsing_extrapolation_dump_zero',
        ),
        pytest.param(
            'compute_extrapolation nep_file dummy_nep.txt dump_interval -1\n' + POTENTIAL,
            'dump_interval should be positive.',
            id='parsing_extrapolation_dump_negative',
        ),
    ],
)
def test_measurement_option_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize(
    'run_input, expected_stderr',
    [
        pytest.param(
            'compute_msd 1 2 group 1\n' + POTENTIAL,
            "Not enough arguments for option 'group'.",
            id='msd_missing_group_value',
        ),
        pytest.param(
            'compute_msd 1 2 all_groups\n' + POTENTIAL,
            "Not enough arguments for option 'all_groups'.",
            id='msd_missing_all_groups_value',
        ),
        pytest.param(
            'compute_msd 1 2 save_every\n' + POTENTIAL,
            "Not enough arguments for option 'save_every'.",
            id='msd_missing_save_every_value',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 all_groups 1 all_groups 1\nrun 2\n',
            "Option 'all_groups' cannot be specified more than once.",
            id='msd_duplicate_all_groups',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every 100 save_every 200\nrun 2\n',
            "Option 'save_every' cannot be specified more than once.",
            id='msd_duplicate_save_every',
        ),
        pytest.param(
            'compute_msd 1 2 group 1 0 all_groups 1\n' + POTENTIAL,
            "Options 'group' and 'all_groups' cannot be used together.",
            id='msd_group_all_groups_conflict',
        ),
        pytest.param(
            'compute_msd 1 2 all_groups 1 group 1 0\n' + POTENTIAL,
            "Options 'group' and 'all_groups' cannot be used together.",
            id='msd_all_groups_group_conflict',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every 0\nrun 2\n',
            'save_every should be positive.',
            id='msd_save_every_zero',
        ),
        pytest.param(
            MSD_RUN_PREFIX + 'compute_msd 1 2 save_every -1\nrun 2\n',
            'save_every should be positive.',
            id='msd_save_every_negative',
        ),
    ],
)
def test_msd_rejection(tmp_path, gpumd_command, run_input, expected_stderr):
    assert_rejected_input(tmp_path, gpumd_command, run_input, expected_stderr, CU_INPUTS)


@pytest.mark.parametrize('interval, frames', [(1, [1, 4, 7, 8]), (2, [2, 6, 9]), (4, [4])])
def test_periodic_measurements(tmp_path, gpumd_command, interval, frames):
    (tmp_path / 'model.xyz').write_text(
        '4\n'
        'pbc="T T T" Lattice="30 0 0 0 30 0 0 0 30" '
        'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n'
        'Si 5 5 5 28 0.002 0 0\n'
        'Si 7.4 5 5 28 -0.002 0 0\n'
        'Si 5 7.4 5 28 0 0.002 0\n'
        'Si 5 5 7.4 28 0 -0.002 0\n'
    )
    for name, value in [('nep.txt', 0.05), ('aux.txt', 0.1)]:
        (tmp_path / name).write_text(
            'nep 1 Si\nformat_version 1\nmodel nep\ncutoff 5.6 4.5 100 80\n'
            'n_max 2 2\nbasis_size 2 2\nl_max 3 0 0\nann 8 0\nenergy_reference 0\n'
            '@ parameters 131\n' + f'{value}\n' * 131 + '@ q_scaler 12\n' + '1\n' * 12
        )
    np.savetxt(tmp_path / 'asi.txt', np.eye(112), fmt='%d', header='Si 112 112', comments='')
    block = (
        'ensemble nve\n'
        'active 3 1 1 1 0 aux.txt\n'
        'dump_observer 2 3 1 1\n'
        'compute_extrapolation nep_file aux.txt asi_file asi.txt '
        f'check_interval {interval} dump_interval 3\n'
        'dump_xyz 1 state.xyz precision double velocity\n'
    )
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\ntime_step 0.1\n' + block + 'run 7\n' + block + 'run 3\n'
    )
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    times = [0.3, 0.6, 1.0]
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'active.out')[:, 0], times)
    assert np.loadtxt(tmp_path / 'observer.out').shape[0] == 4
    headers = (tmp_path / 'observer.xyz').read_text().splitlines()[1::6]
    np.testing.assert_allclose([float(h.split()[0].split('=')[1]) for h in headers], times)

    def positions(name):
        lines = (tmp_path / name).read_text().splitlines()
        assert len(lines) % 6 == 0
        return np.array(
            [[line.split()[1:4] for line in lines[i + 2:i + 6]] for i in range(0, len(lines), 6)],
            dtype=float,
        )

    trajectory = positions('state.xyz')
    assert len(trajectory) == 10
    expected = trajectory[np.array(frames) - 1]
    actual = positions('extrapolation_dump.xyz')
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


@pytest.mark.fast
def test_dump_shock_nemd_temperature(tmp_path, gpumd_command):
    speed = np.sqrt(3 * 8.617343e-5 * 300 / 40) / 10.18051
    with (tmp_path / 'model.xyz').open('w') as model:
        model.write(
            '39\nLattice="29 0 0 0 20 0 0 0 20" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n'
        )
        for n, x, drift in [(19, 5, 0.001), (20, 15, -0.001)]:
            for i in range(n):
                angle = 2 * np.pi * i / n
                model.write(f'Ar {x} {2 + 4 * (i % 5)} {2 + 4 * (i // 5)} 40 {drift} '
                            f'{speed * np.cos(angle)} {speed * np.sin(angle)}\n')
    (tmp_path / 'potential.txt').write_text('lj 1 Ar\n0 1 2\n')
    (tmp_path / 'run.in').write_text(
        POTENTIAL + 'time_step 1\nensemble nve\ndump_shock_nemd interval 1 bin_size 10\nrun 1\n'
    )
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'vp_hist.txt'), [0.1, -0.1, 0])
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'temperature_hist.txt'), [300, 300, 0])


def _run_xyz(path, gpumd_command, commands, workers, background):
    with (path / 'model.xyz').open('w') as model:
        model.write(
            '16000\npbc="T T T" Lattice="120 0 0 0 120 0 0 0 240" '
            'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\n'
        )
        for i in range(16000):
            symbol, mass = ('Si', 28) if (i // 4) % 2 == 0 else ('Ge', 73)
            x, y, z = i % 20, i // 20 % 20, i // 400
            group = i % 4 if i else 3
            velocity = 0.001 if i % 2 == 0 else -0.001
            model.write(f'{symbol} {6*x+1} {6*y+1} {6*z+1} {mass} {velocity} 0 0 {group} {i%3}\n')
    (path / 'lj.txt').write_text('lj 2 Si Ge\n' + '0.1 2.1 4.5\n' * 4)
    (path / 'run.in').write_text('potential lj.txt\ntime_step 1\n' + commands)
    env = dict(os.environ, GPUMD_OUTPUT_THREADS=str(workers), GPUMD_ASYNC_XYZ=str(background))
    env.update(resolve_device_environment(None))
    return subprocess.run(
        [gpumd_command], cwd=path, env=env, capture_output=True, text=True, timeout=120
    )


def test_xyz_output_threads(tmp_path, gpumd_command):
    fields = 'precision double mass velocity force group_labels'
    block = (
        'ensemble nve\ndump_restart 2\n'
        f'dump_xyz 1 state.xyz {fields}\n'
        f'dump_xyz 1 part.xyz group 0 3 split 2 {fields}\n'
    )
    commands = (
        block + f'dump_xyz 3 low.xyz group 0 0 {fields}\n'
        f'dump_xyz 3 edge.xyz group 0 1 {fields}\nrun 3\n' + block + 'run 2\n'
    )
    reference = {}
    for workers, background in ((1, 0), (2, 1), (4, 0), (8, 1)):
        path = tmp_path / f'{workers}-{background}'
        path.mkdir()
        result = _run_xyz(path, gpumd_command, commands, workers, background)
        assert result.returncode == 0, result.stdout + result.stderr
        files = {f.name: f.read_bytes() for f in path.glob('*.xyz') if f.name != 'model.xyz'}
        if workers == 1:
            reference = files
        else:
            assert files.keys() == reference.keys()
            for name in files:
                assert files[name] == reference[name], name

    state = reference['state.xyz'].splitlines()
    assert len(state) == 5 * 16002
    parts = []
    for index, count in enumerate((2, 1, 2), 1):
        lines = reference[f'part_{index:04d}.xyz'].splitlines()
        assert len(lines) == count * 4003
        parts.extend(lines)
    for step in range(5):
        frame = state[step * 16002:(step + 1) * 16002]
        part = parts[step * 4003:(step + 1) * 4003]
        assert frame[0] == b'16000' and part[0] == b'4001'
        assert frame[1] == part[1] and frame[1].startswith(f'Time={step + 1}.00000000 '.encode())
        assert float(frame[2].split()[1]) == pytest.approx(1 + 0.001 * (step + 1))
        assert part[2:] == [frame[2]] + frame[5::4]
    third = state[2 * 16002:3 * 16002]
    assert reference['low.xyz'].splitlines() == [b'3999', third[1]] + third[6::4]
    assert reference['edge.xyz'].splitlines() == [b'4000', third[1]] + third[3::4]
    restart = reference['restart.xyz'].splitlines()
    assert len(restart) == 16002 and restart[0] == b'16000'
    for row, saved in zip(state[-16000:], restart[2:]):
        fields = row.split()
        assert saved.split() == fields[:8] + fields[-2:]


@pytest.mark.parametrize('workers, background, error', [
    (0, 1, 'GPUMD_OUTPUT_THREADS'),
    (9, 1, 'GPUMD_OUTPUT_THREADS'),
    (2, 2, 'GPUMD_ASYNC_XYZ'),
])
def test_xyz_output_options(tmp_path, gpumd_command, workers, background, error):
    commands = 'ensemble nve\ndump_xyz 1 state.xyz\nrun 1\n'
    result = _run_xyz(tmp_path, gpumd_command, commands, workers, background)
    assert result.returncode == 1, result.stdout + result.stderr
    assert error in result.stderr


@pytest.mark.skipif(not Path('/dev/full').is_char_device(), reason='requires /dev/full')
@pytest.mark.parametrize('background', [0, 1])
def test_xyz_output_write_failure(tmp_path, gpumd_command, background):
    commands = 'ensemble nve\ndump_xyz 1 /dev/full\nrun 1\n'
    result = _run_xyz(tmp_path, gpumd_command, commands, 4, background)
    assert result.returncode == 1, result.stdout + result.stderr
    assert 'Failed to write XYZ data' in result.stderr


def _run_structure(tmp_path, gpumd_command, cutoff, positions, command):
    (tmp_path / 'potential.txt').write_text(f'lj 1 Ar\n0 1 {cutoff}\n')
    (tmp_path / 'model.xyz').write_text(
        f'{len(positions)}\nLattice="36 0 0 0 36 0 0 0 36" '
        'Properties=species:S:1:pos:R:3:vel:R:3\n' +
        ''.join(f'Ar {x} {y} {z} 0 0 0\n' for x, y, z in positions))
    (tmp_path / 'run.in').write_text(POTENTIAL + f'time_step 0\nensemble nve\n{command}\nrun 1\n')
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.fast
@pytest.mark.parametrize('cutoff', [2.5, 7])
@pytest.mark.parametrize('mode', ['nnn 2', 'cutoff 3'])
def test_orientorder_ties_and_isolated_atom(tmp_path, gpumd_command, cutoff, mode):
    positions = [(10, 10, 10), (12, 10, 10), (10, 12, 10), (9, 10, 10), (23, 23, 23)]
    _run_structure(tmp_path, gpumd_command, cutoff, positions, f'compute_orientorder 1 {mode} 1 4')
    q4 = np.loadtxt(tmp_path / 'orientorder.out', skiprows=2)
    assert np.isfinite(q4).all() and q4[-1] == 0
    if mode == 'nnn 2':
        assert q4[0] == pytest.approx(1.0)


@pytest.mark.fast
@pytest.mark.parametrize('cutoff', [2.5, 4])
def test_adf_cutoff_precision(tmp_path, gpumd_command, cutoff):
    positions = [(10, 10, 10), (12.99999999, 10, 10), (10, 12, 10)]
    _run_structure(tmp_path, gpumd_command, cutoff, positions, 'compute_adf 1 9 0 3')
    adf = np.loadtxt(tmp_path / 'adf.out')
    np.testing.assert_allclose(adf[:, 1], [0, 0, 0, 0, 0.05, 0, 0, 0, 0])
