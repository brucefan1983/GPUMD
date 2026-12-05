import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from d3_heat_reference import CN_CUTOFF, D3_CUTOFF, geometry, reference


DESCRIPTION = """One-step NEP and qNEP tests for the D3 potential heat current.

Run with python3 tests_pytest/test_d3_heat_current.py --gpumd ./src/gpumd.
Subtract the matching run without D3 to isolate the dispersion contribution.
"""


VELOCITIES = np.array([[.014, -.009, .006], [-.008, .011, .003],
                       [.005, .004, -.012], [-.003, -.007, .010]])
TIME_UNIT_FS = 10.18051


def model_text(family):
    parameters = [0.45, 0.25, 0.12, 0.6, 0.14]
    if family == 'qnep1':
        parameters += [0.4, 1.0]
    parameters += [0.0, 1.0, 0.8]
    return (f'nep 1 H\nformat_version 1\nmodel {family}\ncutoff 3 3 64 64\n'
            'n_max 0 0\nbasis_size 0 0\nl_max 2 0 0\nann 1 0\nenergy_reference 0\n'
            f'@ parameters {len(parameters)}\n' + '\n'.join(map(str, parameters))
            + '\n@ q_scaler 3\n1\n1\n1\n')


def run_gpumd(exe, directory, family, box, damping=None, output='full'):
    directory.mkdir()
    lengths, positions = geometry(box)
    lattice = ' '.join(map(str, np.diag(lengths).ravel()))
    header = f'Lattice="{lattice}" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1'
    atoms = ['H ' + ' '.join(f'{x:.16g}' for x in (*position, *velocity)) + ' 0'
             for position, velocity in zip(positions, VELOCITIES)]
    (directory / 'model.xyz').write_text('\n'.join([str(len(atoms)), header, *atoms]) + '\n')
    (directory / 'nep.txt').write_text(model_text(family))
    commands = ['potential nep.txt']
    if family == 'qnep1':
        commands.append('kspace ewald')
    if damping is not None:
        selector = '' if family == 'qnep1' else f' {damping}'
        commands.append(f'dftd3 pbe {D3_CUTOFF} {CN_CUTOFF}{selector}')
    commands.extend(['ensemble nve', 'time_step 0'])
    if output != 'jp':
        virial = ' virial' if output == 'full' else ''
        commands.append(f'dump_xyz 1 result.xyz force potential{virial} precision double')
    if output != 'plain':
        commands.append('compute 0 1 1 jp')
    (directory / 'run.in').write_text('\n'.join([*commands, 'run 1']) + '\n')
    with (directory / 'gpumd.log').open('w') as log:
        proc = subprocess.run([str(exe)], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                              timeout=120)
    if proc.returncode:
        raise RuntimeError(f'{directory}: GPUMD exit {proc.returncode}\n'
                           + (directory / 'gpumd.log').read_text()[-2500:])

    result = {}
    if output != 'jp':
        lines = (directory / 'result.xyz').read_text().splitlines()
        assert len(lines) == len(atoms) + 2 and int(lines[0]) == len(atoms), directory
        fields = dict(token.split('=', 1) for token in shlex.split(lines[1]) if '=' in token)
        result['sum_W'] = np.array(fields['virial'].split(), dtype=float).reshape(3, 3)
        rows = [line.split() for line in lines[2:]]
        assert all(row[0] == 'H' for row in rows), directory
        data = np.array([row[1:] for row in rows], dtype=float)
        assert data.shape == (len(atoms), 16 if output == 'full' else 7), directory
        np.testing.assert_allclose(data[:, :3], positions, rtol=0, atol=1e-12)
        result['F'] = data[:, 3:6]
        result['U'] = data[:, 6]
        if output == 'full':
            result['W'] = data[:, 7:].reshape(-1, 3, 3)
    if output != 'plain':
        jp = np.loadtxt(directory / 'compute.out', ndmin=2)
        assert jp.shape == (1, 3), directory
        result['jp'] = jp[0]
    return result


def compare(label, observed, expected):
    tolerance = {'U': 1e-6, 'F': 3e-6, 'sum_W': 4e-6, 'W': 2e-6, 'jp': 5e-7}
    errors = {key: np.max(np.abs(value - expected[key])) for key, value in observed.items()}
    failed = [key for key, error in errors.items()
              if not np.isfinite(error) or error > tolerance[key]]
    numbers = '  '.join(f'{key}={error:.3g}' for key, error in errors.items())
    print(f'{"FAIL" if failed else "PASS"} {label}  {numbers}', flush=True)
    return [f'{label} {key}: max error {errors[key]:.4g} > {tolerance[key]:.4g}' for key in failed]


def run_suite(exe, directory):
    failures = []
    for box in ('large', 'small'):
        lengths, positions = geometry(box)
        references = {}
        for damping in ('bj', 'zero'):
            u, f, w = reference(damping, lengths, positions)
            references[damping] = {'U': u, 'F': f, 'W': w, 'sum_W': w.sum(axis=0),
                                   'jp': np.einsum('iab,ib->a', w, VELOCITIES * TIME_UNIT_FS)}
        for family in ('nep', 'qnep1'):
            base = run_gpumd(exe, directory / f'{box}-{family}-base', family, box)
            for damping in (('bj', 'zero') if family == 'nep' else ('bj',)):
                label = f'{box}-{family}-{damping}'
                full = run_gpumd(exe, directory / label, family, box, damping)
                d3 = {key: value - base[key] for key, value in full.items()}
                failures += compare(label, d3, references[damping])
                if box == 'large' and family == 'nep' and damping == 'bj':
                    for mode in ('jp', 'plain'):
                        label_mode = f'{label}-{mode}'
                        one = run_gpumd(exe, directory / label_mode, family, box, damping, mode)
                        d3 = {key: value - base[key] for key, value in one.items()}
                        failures += compare(label_mode, d3, references[damping])
    if failures:
        raise AssertionError('\n' + '\n'.join(failures))
    print('All D3 heat-current checks passed.', flush=True)


def test_d3_heat_current(tmp_path, gpumd_command):
    run_suite(Path(gpumd_command).resolve(), tmp_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument('--gpumd', type=Path, default=Path(__file__).resolve().parents[1] / 'src/gpumd')
    parser.add_argument('--workdir', type=Path, help='parent directory for inputs, logs and outputs')
    args = parser.parse_args()
    exe = args.gpumd.resolve()
    if not exe.is_file():
        parser.error(f'GPUMD executable not found: {exe}')
    if args.workdir:
        args.workdir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='d3-heat-', dir=args.workdir)).resolve()
    print(f'GPUMD inputs and logs: {run}', flush=True)
    run_suite(exe, run)
