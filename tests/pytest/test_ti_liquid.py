"""Check liquid TI energies against the configuration at each sampled MD step."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.common.output_checks import validate_csv_output, validate_yaml_output
from tests.common.post_checks import read_extxyz
from tests.common.runtime import resolve_device_environment


SI_MODEL = Path(__file__).resolve().parents[2] / 'potentials/nep/Si_2022_NEP4_3body.txt'


def _uf_per_atom(frame):
    # One Si pair across the x boundary, safely inside the 5 A radial cutoff.
    a, b = frame['arrays']['pos']
    delta = b - a
    delta -= 30.0 * np.rint(delta / 30.0)
    r2 = delta @ delta
    assert 0 < r2 < 5.0**2
    # Match the UF temperature conversion. Count the pair once, then divide by N.
    return -25 * 8.6173e-5 * 1000 * np.log1p(-np.exp(-r2 / 2.0)) / 2


@pytest.mark.fast
@pytest.mark.parametrize(
    'schedule, steps, sampled',
    [
        pytest.param('tequil 2 tswitch 4', 12, [2, 3, 4, 5, 6, 8, 9, 10, 11], id='equilibrated'),
        pytest.param('tequil 0 tswitch 4', 8, list(range(8)), id='first-step'),
        pytest.param('', 10, list(range(1, 10)), id='automatic'),
    ],
)
def test_ti_liquid_same_frame(tmp_path, gpumd_command, schedule, steps, sampled):
    shutil.copyfile(SI_MODEL, tmp_path / 'potential.txt')
    (tmp_path / 'model.xyz').write_text(
        '2\nLattice="30 0 0 0 30 0 0 0 30" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n'
        'Si  1.2 6 6  0.015 0 0\n'
        'Si 28.8 6 6 -0.015 0 0\n'
    )
    (tmp_path / 'run.in').write_text(
        'potential potential.txt\n'
        'time_step 0.2\n'
        f'ensemble ti_liquid temp 1000 tperiod 100 {schedule} press 0 sigmasqrd 2 p 25\n'
        'dump_xyz 1 state.xyz precision double velocity force potential\n'
        'dump_thermo 1\n'
        f'run {steps}\n'
    )
    result = subprocess.run(
        [gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=60,
        env={**os.environ, **resolve_device_environment(None)},
    )
    assert result.returncode == 0, result.stdout + result.stderr

    # dump_xyz writes after compute2, so frame 0 is the end of MD step 0.
    frames = read_extxyz(tmp_path / 'state.xyz')
    assert len(frames) == steps
    uf = np.array([_uf_per_atom(frame) for frame in frames])
    pe = np.array([frame['arrays']['energy_atom'].mean() for frame in frames])
    csv = (tmp_path / 'ti_liquid.csv').read_text()
    validate_csv_output(csv, 'ti_liquid.csv')
    lines = csv.splitlines()
    assert lines[0] == 'lambda,dlambda,pe,eUF'
    values = np.loadtxt(lines[1:], delimiter=',', ndmin=2)
    assert values.shape == (len(sampled), 4)
    _, dlambda, reported_pe, reported_uf = values.T
    # A stationary trajectory would also pass with a one-step lag.
    weighted = np.asarray(sampled)[dlambda != 0]
    assert any(i > 0 and abs(uf[i] - uf[i - 1]) > 1e-5 for i in weighted)
    # CSV uses %e and the UF kernel uses logf.
    np.testing.assert_allclose(reported_pe, pe[sampled], rtol=6e-7, atol=1e-9)
    np.testing.assert_allclose(reported_uf, uf[sampled], rtol=6e-7, atol=1e-7)

    yaml = (tmp_path / 'ti_liquid.yaml').read_text()
    validate_yaml_output(yaml, 'ti_liquid.yaml')
    summary = {k: float(v) for k, v in (line.split(':') for line in yaml.splitlines())}
    work = 0.5 * np.sum((reported_pe - reported_uf) * np.abs(dlambda))
    # Allow for rounding in the CSV and the six decimal places in the YAML.
    assert summary['ES_diff'] == pytest.approx(work, abs=2e-6)
    assert summary['F'] == pytest.approx(summary['E_UFmodel'] + work, abs=2e-6)
    assert summary['G'] == summary['F']  # zero pressure
