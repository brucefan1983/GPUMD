import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from long_range_heat_models import CUTOFF, FAMILIES, amplitudes, geometry, gradients, model_text
from long_range_heat_reference import reference


DESCRIPTION = """One-step GPU tests for long-range site virials and heat currents."""


TIME_UNIT_FS = 10.18051
VELOCITY = np.array([[.014, -.009, .006], [-.008, .011, .003],
                     [.005, .004, -.012], [-.003, -.007, .010]])
FINE = 'pppm 0.32'
COARSE = 'pppm 1.4'


def expected(family, symbols, lengths, positions, *, converged):
    charges, dispersion = amplitudes(family, symbols, lengths, positions)
    dq, ds = gradients(family, symbols, lengths, positions)
    channels = []
    if charges is not None:
        mode = 'qnep3' if family == 'qnep3_vdw' else family
        channels.append(reference(mode, positions, lengths, charges, dq, CUTOFF,
                                  converged=converged))
    if dispersion is not None:
        channels.append(reference('vdw', positions, lengths, dispersion, ds, CUTOFF,
                                  converged=converged))
    return tuple(np.sum(parts, axis=0) for parts in zip(*channels))


def run_gpumd(exe, directory, family, box, solver, outputs):
    directory.mkdir()
    symbols, lengths, positions = geometry(box)
    lattice = ' '.join(map(str, np.diag(lengths).ravel()))
    header = f'Lattice="{lattice}" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1'
    rows = [str(len(symbols)), header]
    for symbol, position, velocity in zip(symbols, positions, VELOCITY):
        rows.append(f'{symbol} ' + ' '.join(f'{v:.16g}' for v in (*position, *velocity)) + ' 0')
    (directory / 'model.xyz').write_text('\n'.join(rows) + '\n')
    (directory / 'nep.txt').write_text(model_text(family))
    dump_fields = {'full': 'potential virial', 'potential': 'potential', 'jp': '', 'jk': ''}[outputs]
    if outputs == 'potential':
        compute = ''
    else:
        fields = 'jp jk' if outputs == 'full' else outputs
        compute = f'compute 0 1 1 {fields}\n'
    (directory / 'run.in').write_text(
        f'potential nep.txt\nkspace {solver}\nensemble nve\ntime_step 0\n'
        f'dump_xyz 1 result.xyz mass velocity {dump_fields} precision double\n'
        f'{compute}run 1\n')
    with (directory / 'gpumd.log').open('w') as log:
        proc = subprocess.run([str(exe)], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                              timeout=120, check=False)
    if proc.returncode:
        raise RuntimeError(f'{directory}: GPUMD exit {proc.returncode}\n'
                           + (directory / 'gpumd.log').read_text()[-3000:])
    count = {'full': 17, 'potential': 8, 'jp': 7, 'jk': 7}[outputs]
    lines = (directory / 'result.xyz').read_text().splitlines()
    assert len(lines) == len(symbols) + 2 and int(lines[0]) == len(symbols), directory
    rows = [s.split() for s in lines[2:]]
    assert tuple(s[0] for s in rows) == tuple(symbols), directory
    data = np.array([[float(v) for v in s[1:]] for s in rows])
    assert data.shape == (len(symbols), count) and np.isfinite(data).all(), directory
    np.testing.assert_allclose(data[:, :3], positions, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data[:, 4:7], VELOCITY, rtol=0, atol=1e-14)
    energy = data[:, 7] if outputs in ('full', 'potential') else None
    virial = data[:, 8:].reshape(-1, 3, 3) if outputs == 'full' else None
    current = None
    if compute:
        current = np.loadtxt(directory / 'compute.out', ndmin=2)
        assert current.shape == (1, 6 if outputs == 'full' else 3), directory
        current = current[0]
    return energy, virial, current, data[:, 3]


def check(label, actual, target, tolerance):
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(target)):
        raise AssertionError(f'{label}: nonfinite value')
    difference = np.abs(actual - target)
    index = np.unravel_index(np.argmax(difference), difference.shape)
    error = difference[index]
    if error > tolerance:
        raise AssertionError(f'{label}{index}: got {actual[index]:.10g}, expected '
                             f'{target[index]:.10g}; max error {error:.3g} > {tolerance:.3g}')
    return error


def jp(virial):
    return np.einsum('iab,ib->a', virial, VELOCITY * TIME_UNIT_FS)


def jk(energy, mass):
    velocity = VELOCITY * TIME_UNIT_FS
    kinetic = .5 * mass * np.sum(velocity**2, axis=1)
    return (velocity * (energy + kinetic)[:, None]).sum(axis=0)


def verify_family(exe, root, family, box):
    symbols, lengths, positions = geometry(box)
    base = root / f'{family}-{box}'
    base.mkdir()
    for solver in ('ewald', FINE):
        energy, virial, correction = expected(family, symbols, lengths, positions,
                                              converged=(solver == FINE))
        out = run_gpumd(exe, base / solver.split()[0], family, box, solver, 'full')
        actual_energy, actual_virial, current, mass = out
        relative = 5e-5 if solver == 'ewald' else 1e-4
        energy_tol = max(3e-7, np.max(np.abs(energy)) * relative)
        virial_tol = max(5e-7, np.max(np.abs(virial)) * relative)
        jp_tol = virial_tol * np.sum(np.abs(VELOCITY)) * TIME_UNIT_FS + 2e-7
        jk_tol = energy_tol * np.max(np.sum(np.abs(VELOCITY), axis=0)) * TIME_UNIT_FS + 2e-7
        label = f'{family}/{box}/{solver}'
        if solver == 'ewald':
            assert np.max(np.abs(correction)) > 2 * virial_tol, f'{label}: weak W fixture'
            assert np.max(np.abs(jp(correction))) > 2 * jp_tol, f'{label}: weak jp fixture'
        err_u = check(label + ' U', actual_energy, energy, energy_tol)
        err_w = check(label + ' W', actual_virial, virial, virial_tol)
        err_j = check(label + ' jp', current[:3], jp(virial), jp_tol)
        check(label + ' jk', current[3:], jk(energy, mass), jk_tol)
        print(f'PASS {label}: max errors U={err_u:.3g} W={err_w:.3g} jp={err_j:.3g}', flush=True)

        if solver != FINE:
            continue
        if box == 'large' and family in ('qnep1', 'nep_vdw', 'qnep3_vdw'):
            isolated, _, _, _ = run_gpumd(exe, base / 'potential_only', family, box, FINE, 'potential')
            _, _, isolated_jk, _ = run_gpumd(exe, base / 'jk_only', family, box, FINE, 'jk')
            check(label + ' U (potential only)', isolated, energy, energy_tol)
            check(label + ' jk (jk only)', isolated_jk, jk(energy, mass), jk_tol)
            check(label + ' U (two paths)', isolated, actual_energy, energy_tol)
            check(label + ' jk (two paths)', isolated_jk, current[3:], jk_tol)
            print(f'PASS {label}: potential-only and jk-only', flush=True)
        if box == 'large' and family == 'qnep3_vdw':
            _, _, isolated_jp, _ = run_gpumd(exe, base / 'jp_only', family, box, FINE, 'jp')
            check(label + ' jp (jp only)', isolated_jp, jp(virial), jp_tol)
            print(f'PASS {label}: jp-only', flush=True)
            _, coarse_virial, _, _ = run_gpumd(exe, base / 'coarse', family, box, COARSE, 'full')
            coarse_error = np.max(np.abs(coarse_virial - virial))
            if not np.isfinite(coarse_error) or coarse_error <= 5 * max(err_w, 1e-5):
                raise AssertionError(f'{label}: W coarse error {coarse_error:.4g}, fine {err_w:.4g}')
            print(f'PASS {family}/{box}: PPPM W coarse={coarse_error:.3g}, fine={err_w:.3g}', flush=True)


def run_suite(exe, directory):
    for box in ('large', 'small'):
        for family in FAMILIES:
            verify_family(exe, directory, family, box)
    print('All long-range heat-current checks passed.', flush=True)


def test_long_range_heat_current(tmp_path, gpumd_command):
    run_suite(Path(gpumd_command).resolve(), tmp_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument('--gpumd', type=Path, default=Path(__file__).resolve().parents[1] / 'src/gpumd')
    parser.add_argument('--workdir', type=Path, help='parent directory for the new run and its logs')
    args = parser.parse_args()
    exe = args.gpumd.resolve()
    if not exe.is_file():
        parser.error(f'GPUMD executable not found: {exe}')
    if args.workdir:
        args.workdir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='heat-current-', dir=args.workdir)).resolve()
    print(f'GPUMD inputs and logs: {run}', flush=True)
    run_suite(exe, run)
