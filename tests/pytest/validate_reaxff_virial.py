import argparse
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ATOMS = (
    ("C", -0.75, 0.03, -0.03, -0.15),
    ("C", 0.78, -0.04, 0.10, -0.15),
    ("H", -1.11, 1.06, 0.12, 0.05),
    ("H", -1.07, -0.61, 0.79, 0.05),
    ("H", -1.13, -0.39, -0.98, 0.05),
    ("H", 1.16, -0.98, 0.45, 0.05),
    ("H", 1.19, 0.70, 0.80, 0.05),
    ("H", 1.21, 0.10, -0.90, 0.05),
    ("O", 0.05, 4.12, 0.01, -0.76),
    ("H", 0.98, 4.30, -0.23, 0.38),
    ("H", -0.15, 3.17, -0.04, 0.38),
    ("O", 2.74, 4.56, -0.69, -0.76),
    ("H", 3.11, 4.98, 0.09, 0.38),
    ("H", 3.27, 3.74, -0.83, 0.38),
)
COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")


def evaluate(root, exe, periodic, qeq, component="xx", strain=0.0, precision="double", dump=True):
    a, b = map("xyz".index, component)

    def deform(x, y, z):
        v = [x, y, z]
        v[b] += strain * v[a]
        return " ".join(map(str, v))

    cell = " ".join([deform(30, 0, 0), deform(0.4, 29, 0), deform(-0.8, 0.9, 28)])
    pbc = "T T T" if periodic else "F F F"
    header = f'Lattice="{cell}" pbc="{pbc}" Properties=species:S:1:pos:R:3:charge:R:1'
    lines = [str(len(ATOMS)), header]
    for symbol, x, y, z, charge in ATOMS:
        pos = deform((x + (0.25 if periodic else 14)) % 30, y + 11, z + 10)
        lines.append(f"{symbol} {pos} {charge}")
    (root / "model.xyz").write_text("\n".join(lines) + "\n")
    tol = "1e-12" if precision == "double" else "1e-6"
    (root / "reax.txt").write_text(
        f"reaxff 3 C H O\nffield ffield.reax.cho\nprecision {precision}\nqeq {qeq}\n"
        f"qeq_tol {tol}\nqeq_check_freq 1\ntabulate {4096 if periodic else 0}\n")
    fields = "charge force potential" + (" virial" if dump else "")
    (root / "run.in").write_text(
        "potential reax.txt\nensemble nve\ntime_step 0\n"
        f"dump_xyz 1 state.xyz precision double {fields}\nrun 1\n")
    output = root / "state.xyz"
    if output.exists():
        output.unlink()
    p = subprocess.run([exe], cwd=root, capture_output=True, text=True, timeout=90)
    if p.returncode or "Finished running GPUMD" not in p.stdout:
        raise RuntimeError(f"{exe} {component} {strain}\n{p.stdout}\n{p.stderr}")
    lines = output.read_text().splitlines()
    assert len(lines) == len(ATOMS) + 2 and int(lines[0]) == len(ATOMS)
    rows = [list(map(float, line.split()[4:])) for line in lines[2:]]
    assert all(len(row) == (14 if dump else 5) and all(map(math.isfinite, row)) for row in rows)
    values = [x for row in rows for x in row[:5]]
    charges = values[::5]
    assert abs(math.fsum(charges)) < 2e-6
    if not qeq:
        assert max(abs(q - atom[-1]) for q, atom in zip(charges, ATOMS)) < 1e-7
    energy = math.fsum(values[4::5])
    reported = float(re.search(r" energy=([^ ]+)", lines[1])[1])
    assert abs(energy - reported) < 1e-8, (energy, reported)
    total = list(map(float, re.search(r' virial="([^"]+)"', lines[1])[1].split()))
    assert len(total) == 9 and all(map(math.isfinite, total))
    if dump:
        summed = [math.fsum(row[5 + i] for row in rows) for i in range(9)]
        error = max(abs(x - y) for x, y in zip(summed, total))
        assert error < (2e-8 if precision == "double" else 2e-5), (summed, total)
    return energy, total, values


def check(root, exe, baseline, periodic, qeq):
    label = f"pbc={int(periodic)} qeq={qeq}"
    _, total, values = evaluate(root, exe, periodic, qeq)
    if baseline:
        for precision, tol in (("double", 2e-8), ("single", 1e-4)):
            if precision == "double":
                current = total + values
            else:
                _, w, data = evaluate(root, exe, periodic, qeq, precision=precision)
                current = w + data
            _, w, data = evaluate(root, baseline, periodic, qeq, precision=precision, dump=False)
            error = max(abs(x - y) for x, y in zip(current, w + data))
            assert error < tol, (label, precision, error)
            print(f"{label} {precision} vs original fast max abs (W, q, F, E) {error:.3g}")
        if not (periodic and qeq):
            _, w, data = evaluate(root, baseline, periodic, qeq)
            error = max(abs(x - y) for x, y in zip(total + values, w + data))
            assert error < 2e-8, (label, "original exact", error)
            print(f"{label} double vs original exact max abs (W, q, F, E) {error:.3g}")
    for component in COMPONENTS:
        a, b = map("xyz".index, component)
        reference = total[3 * a + b]
        estimates = []
        for h in (2e-5, 1e-5):
            plus, _, vp = evaluate(root, exe, periodic, qeq, component, h)
            minus, _, vm = evaluate(root, exe, periodic, qeq, component, -h)
            if component == "xx" and qeq:
                assert max(abs(x - y) for x, y in zip(vp[::5], vm[::5])) > 1e-7
            estimates.append((minus - plus) / (2 * h))
        fd = (4 * estimates[1] - estimates[0]) / 3
        error = abs(fd - reference)
        print(f"{label} {component} W={reference:.10g} FD={fd:.10g} abs={error:.3g} eV")
        assert abs(estimates[1] - estimates[0]) < 3e-6 and error < 2e-7, (label, component, estimates)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable the numerical checks.")
    parser = argparse.ArgumentParser(description="Check ReaxFF total virial with LAMMPS ffield.reax.cho")
    parser.add_argument("gpumd", type=Path)
    parser.add_argument("ffield", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="reaxff-virial-") as tmp:
        root = Path(tmp)
        shutil.copyfile(args.ffield, root / "ffield.reax.cho")
        baseline = args.baseline.resolve() if args.baseline else None
        for periodic in (False, True):
            for qeq in (0, 1):
                check(root, args.gpumd.resolve(), baseline, periodic, qeq)
    print("ReaxFF total virial PASS")


if __name__ == "__main__":
    main()
