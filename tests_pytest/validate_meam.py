"""Compare GPUMD's public MEAM interface against a LAMMPS meam executable."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


CASES = {
    "Fe": ("Fe.meam", ("Fe",), 2.8285, ((0, 0, 0), (0.5, 0.5, 0.5))),
    "Ge": (
        "Ge.meam", ("Ge",), 5.6580326381,
        ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0),
         (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25)),
    ),
    "Ga_In": ("GaIn.meam", ("Ga", "In"), 5.6552, ((0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0.5))),
    "Al_Co_Fe": ("FeCoAl.meam", ("Fe", "Co", "Al"), 5.15,
                 ((0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0.5))),
}


FE_SCREENING_LIBRARY = (
    "'Fe' 'bcc' 8 26 55.85 4.2 2.1 2.3 2.1 2.4 2.86 4.3 0.9 1 1.1 1.2 1.3 1 3\n"
)


def execute(executable, cwd, log_name, *args):
    with (cwd / log_name).open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [str(executable), *args], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
            timeout=90, check=False,
        )
    if result.returncode:
        raise RuntimeError((cwd / log_name).read_text(encoding="utf-8", errors="replace"))


def write_gpumd(cwd, symbols, types, positions, length, periodic, steps, dt):
    lattice = " ".join(f"{i:.17g}" for i in (np.eye(3) * length).ravel())
    pbc = "T T T" if periodic else "F F F"
    header = f'{len(types)}\nLattice="{lattice}" pbc="{pbc}" Properties=species:S:1:pos:R:3:vel:R:3\n'
    rows = [
        f"{symbols[t]} {' '.join(f'{x:.17g}' for x in xyz)} 0 0 0\n"
        for t, xyz in zip(types, positions)
    ]
    (cwd / "model.xyz").write_text(header + "".join(rows), encoding="ascii")
    thermo = "dump_thermo 1\n" if steps > 1 else ""
    (cwd / "run.in").write_text(
        f"potential meam.txt\ntime_step {dt}\nensemble nve\n"
        f"{thermo}dump_xyz {steps} gpumd.xyz precision double force potential virial\nrun {steps}\n",
        encoding="ascii",
    )
    (cwd / "gpumd.xyz").unlink(missing_ok=True)
    (cwd / "thermo.out").unlink(missing_ok=True)


def gpumd_results(executable, cwd, symbols, types, positions, length, periodic, steps=1, dt=0):
    write_gpumd(cwd, symbols, types, positions, length, periodic, steps, dt)
    execute(executable, cwd, "gpumd.log")
    rows = np.loadtxt(cwd / "gpumd.xyz", skiprows=2, usecols=range(1, 17), ndmin=2)
    return rows[:, 3:6], rows[:, 6], rows[:, 7:].reshape(-1, 3, 3).sum(axis=0)


def lammps_results(executable, cwd, symbols, types, positions, length, periodic):
    header = (
        f"MEAM validation\n\n{len(types)} atoms\n{len(symbols)} atom types\n"
        f"0 {length:.17g} xlo xhi\n0 {length:.17g} ylo yhi\n0 {length:.17g} zlo zhi\n\nAtoms # atomic\n\n"
    )
    rows = [
        f"{i} {t + 1} {' '.join(f'{x:.17g}' for x in xyz)}\n"
        for i, (t, xyz) in enumerate(zip(types, positions), 1)
    ]
    (cwd / "system.data").write_text(header + "".join(rows), encoding="ascii")
    descriptor = (cwd / "meam.txt").read_text(encoding="ascii").splitlines()
    library, params = descriptor[1:3]
    names = " ".join(symbols) if len(descriptor) == 3 else " ".join(descriptor[3].split()[1:])
    boundary = "p p p" if periodic else "f f f"
    (cwd / "in.lmp").write_text(
        f"units metal\natom_style atomic\nboundary {boundary}\nread_data system.data\n"
        f"\npair_style meam\npair_coeff * * {library} {names} {params} {names}\n"
        "# Include screening neighbors beyond the pair cutoff.\nneighbor 2.0 bin\n\n"
        "compute e all pe/atom\ncompute pvir all pressure NULL virial\n"
        "thermo_style custom step pe c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]\n"
        "thermo_modify format float %.17g\nrun 0 post no\n\n"
        'write_dump all custom lammps.dump id fx fy fz c_e modify sort id format float "%.17g"\n'
        "# Virial pressure tensor in bar: xx yy zz xy xz yz.\n"
        'print "$(c_pvir[1]:%.17g) $(c_pvir[2]:%.17g) $(c_pvir[3]:%.17g) '
        '$(c_pvir[4]:%.17g) $(c_pvir[5]:%.17g) $(c_pvir[6]:%.17g)" file virial.dat screen no\n',
        encoding="ascii",
    )
    execute(executable, cwd, "lammps.log", "-in", "in.lmp", "-log", "none")
    data = np.loadtxt(cwd / "lammps.dump", skiprows=9, ndmin=2)
    np.testing.assert_array_equal(data[:, 0], np.arange(1, len(types) + 1))
    xx, yy, zz, xy, xz, yz = np.loadtxt(cwd / "virial.dat") * length**3 / 1602176.5
    return data[:, 1:4], data[:, 4], np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def evaluate(gpumd, lammps, cwd, label, symbols, types, positions, length, periodic):
    actual = gpumd_results(gpumd, cwd, symbols, types, positions, length, periodic)
    expected = lammps_results(lammps, cwd, symbols, types, positions, length, periodic)
    error = [float(np.max(np.abs(a - b))) for a, b in zip(actual, expected)]
    print(f"{label}: max |dF|={error[0]:.3g} eV/A, |dE_atom|={error[1]:.3g} eV, "
          f"|dW|={error[2]:.3g} eV", flush=True)
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-5, rtol=1e-6)
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(actual[2], expected[2], atol=5e-4, rtol=1e-6)
    np.testing.assert_allclose(actual[0].sum(axis=0), 0.0, atol=1e-8)

    if not periodic:
        shifted = positions.copy()
        displacement = 2e-5
        shifted[2, 1] += displacement
        plus = gpumd_results(gpumd, cwd, symbols, types, shifted, length, False)[1].sum()
        shifted[2, 1] -= 2 * displacement
        minus = gpumd_results(gpumd, cwd, symbols, types, shifted, length, False)[1].sum()
        np.testing.assert_allclose(actual[0][2, 1], -(plus - minus) / (2 * displacement), atol=3e-6)


def test_case(gpumd, lammps, source, cwd, case):
    parameter_file, symbols, lattice, basis = CASES[case]
    shutil.copyfile(source / "library.meam", cwd / "library.meam")
    shutil.copyfile(source / parameter_file, cwd / parameter_file)
    (cwd / "meam.txt").write_text(
        f"meam {len(symbols)} {' '.join(symbols)}\nlibrary.meam\n{parameter_file}\n",
        encoding="ascii",
    )
    rng = np.random.default_rng(104)
    p = np.array(basis)
    # The Fe cutoff and shared skin require a periodic thickness above 15 angstrom.
    repeats = 6 if case == "Fe" else 4
    positions = (
        np.indices((repeats,) * 3).reshape(3, -1).T[:, None, :] + p[None, :, :]
    ).reshape(-1, 3) * lattice
    types = np.arange(len(positions)) % len(symbols)
    positions += rng.normal(0.0, 0.022, positions.shape)
    length = repeats * lattice
    positions %= length
    evaluate(gpumd, lammps, cwd, f"{case} periodic", symbols, types, positions, length, True)
    drifts = []
    for steps, dt in ((24, 0.2), (192, 0.025)):
        gpumd_results(gpumd, cwd, symbols, types, positions, length, True, steps=steps, dt=dt)
        total = np.loadtxt(cwd / "thermo.out", usecols=(1, 2), ndmin=2).sum(axis=1)
        assert len(total) == steps
        drifts.append(np.ptp(total) / len(types))
    coarse, fine = drifts
    print(f"{case} NVE: energy range {coarse:.3g} and {fine:.3g} eV/atom "
          "at 0.2 and 0.025 fs", flush=True)
    assert fine < 2e-6 and (coarse < 2e-6 or fine < coarse / 2)
    xyz = np.array([[8, 8, 8], [10.61, 8, 8], [9.35, 9.79, 8.11], [9.25, 7.65, 10.33]])
    evaluate(gpumd, lammps, cwd, f"{case} cluster", symbols, np.arange(4) % len(symbols),
             xyz, 18.0, False)
    if case == "Fe":
        # 125 atoms exercise a partial block and both cached and uncached screening.
        positions = 5.0 + 2.0 * np.indices((5, 5, 5)).reshape(3, -1).T
        positions += rng.normal(0.0, 0.022, positions.shape)
        evaluate(gpumd, lammps, cwd, "Fe mixed neighbor counts", symbols,
                 np.zeros(len(positions), dtype=int), positions, 24.0, False)


def test_reference_lattices(gpumd, lammps, root):
    symbols = ("Al", "Fe")
    xyz = np.array([[8, 8, 8], [10.61, 8, 8], [9.35, 9.79, 8.11], [9.25, 7.65, 10.33]])
    lattices = ("fcc", "bcc", "hcp", "dia", "dia3", "dim", "sc", "b1", "b2", "c11",
                "l12", "ch4", "lin", "zig", "tri")
    density_forms = (3, 0, 1, 4, -5)
    for index, name in enumerate(lattices):
        cwd = root / name
        cwd.mkdir()
        first_form = density_forms[index % len(density_forms)]
        second_form = density_forms[(index + 1) % len(density_forms)]
        (cwd / "library.meam").write_text(
            f"'Al_example' 'dia' 4 13 26.98 4.4 2.1 2.3 2.2 2.1 5.4 3.4 0.9 1 1.1 1.2 1.3 1 {first_form}\n"
            f"'Fe_example' 'bcc' 8 26 55.85 4.7 2.5 2.1 2.4 2.2 2.9 4.3 0.6 1 1.2 1.3 1.4 1 {second_form}\n",
            encoding="ascii",
        )
        (cwd / "parameters.meam").write_text(
            f"lattce(1,2)='{name}'\nre(1,2)=2.5\nEc(1,2)=3.5\nalpha(1,2)=4.5\n"
            f"nn2(1,2)={int(name != 'c11')}\nialloy={index % 3}\n"
            f"erose_form={index % 3}\nmixture_ref_t={int(index % 4 == 1)}\n"
            f"bkgd_dyn={int(index % 4 == 2)}\nemb_lin_neg={int(index % 4 == 3)}\n"
            "theta(1,2)=117\nrc=5.0\nCmin(1,1,2)=0.8\nCmin(2,2,1)=0.8\n",
            encoding="ascii",
        )
        (cwd / "meam.txt").write_text(
            "meam 2 Al Fe\nlibrary.meam\nparameters.meam\n"
            "library_elements Al_example Fe_example\n", encoding="ascii",
        )
        evaluate(gpumd, lammps, cwd, name, symbols, np.arange(4) % 2, xyz, 18.0, False)


def test_screening_boundaries(gpumd, lammps, root):
    cwd = root / "screening_boundaries"
    cwd.mkdir()
    (cwd / "library.meam").write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    cmin, cmax = 1.1, 2.05
    (cwd / "parameters.meam").write_text(
        f"rc=5.0\nnn2(1,1)=1\nCmin(1,1,1)={cmin}\nCmax(1,1,1)={cmax}\n",
        encoding="ascii",
    )
    (cwd / "meam.txt").write_text("meam 1 Fe\nlibrary.meam\nparameters.meam\n", encoding="ascii")

    # An isosceles triangle with half-bond length a and height h has C=(h/a)^2.
    half_bond = 1.25
    for name, limit in (("Cmin", cmin), ("Cmax", cmax)):
        for side, delta in (("below", -1e-4), ("above", 1e-4)):
            height = half_bond * np.sqrt(limit + delta)
            positions = 16.0 + np.array([[-half_bond, 0, 0], [half_bond, 0, 0], [0, height, 0]])
            evaluate(
                gpumd, lammps, cwd, f"{name} {side}", ("Fe",),
                np.zeros(3, dtype=int), positions, 32.0, False,
            )

    # Every point on the shell lies inside the central atom's candidate radius.
    # The center has exactly 63, 64 or 65 candidates without periodic aliases.
    for count in (63, 64, 65):
        index = np.arange(count, dtype=float)
        z = 1.0 - 2.0 * (index + 0.5) / count
        angle = np.pi * (3.0 - np.sqrt(5.0)) * index
        xy = np.sqrt(1.0 - z * z)
        shell = 4.4 * np.column_stack((xy * np.cos(angle), xy * np.sin(angle), z))
        positions = 16.0 + np.vstack((np.zeros((1, 3)), shell))
        evaluate(
            gpumd, lammps, cwd, f"{count} screening candidates", ("Fe",),
            np.zeros(count + 1, dtype=int), positions, 32.0, True,
        )


def test_large_box_requirement(gpumd, root):
    cwd = root / "large_box"
    cwd.mkdir()
    (cwd / "library.meam").write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    (cwd / "parameters.meam").write_text("rc=5.0\nCmin(1,1,1)=1.1\nCmax(1,1,1)=2.0\n", encoding="ascii")
    (cwd / "meam.txt").write_text("meam 1 Fe\nlibrary.meam\nparameters.meam\n", encoding="ascii")

    positions = np.array([[4.0, 4.0, 4.0], [6.5, 4.0, 4.0], [5.25, 5.8, 4.0]])
    types = np.zeros(len(positions), dtype=int)

    def expect_small_box(label, length, *, triclinic=False, deform=False):
        steps, dt = (4, 1) if deform else (1, 0)
        write_gpumd(cwd, ("Fe",), types, positions, length, True, steps, dt)
        if triclinic:
            model = cwd / "model.xyz"
            original = model.read_text(encoding="ascii")
            orthogonal = 'Lattice="16 0 0 0 16 0 0 0 16"'
            tilted = 'Lattice="16 0 0 8 16 0 0 0 16"'
            assert orthogonal in original
            model.write_text(original.replace(orthogonal, tilted), encoding="ascii")
        if deform:
            control = cwd / "run.in"
            run_input = control.read_text(encoding="ascii")
            control.write_text(run_input.replace("run 4\n", "deform xx -0.01\nrun 4\n"), encoding="ascii")
        result = subprocess.run(
            [str(gpumd)], cwd=cwd, capture_output=True, text=True, timeout=90, check=False,
        )
        assert result.returncode != 0, label
        output = result.stdout + result.stderr
        assert "MEAM periodic x thickness" in output, (label, output)

    gpumd_results(gpumd, cwd, ("Fe",), types, positions, 15.001, True)
    gpumd_results(gpumd, cwd, ("Fe",), types, positions, 14.999, False)
    expect_small_box("below the threshold", 14.999)
    expect_small_box("equal to the threshold", 15.0)
    expect_small_box("triclinic perpendicular thickness", 16.0, triclinic=True)
    expect_small_box("compression crosses the threshold", 15.015, deform=True)
    print("MEAM large-box boundary and deformation: PASS", flush=True)


def test_sparse_candidate_capacity(gpumd, root):
    cwd = root / "sparse_capacity"
    cwd.mkdir()
    (cwd / "library.meam").write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    (cwd / "parameters.meam").write_text("rc=5.0\n", encoding="ascii")
    (cwd / "meam.txt").write_text("meam 1 Fe\nlibrary.meam\nparameters.meam\n", encoding="ascii")

    # All atoms land in one shared cell for F F F, but their separation exceeds
    # the shared search radius. The old cell-only bound tried to reserve 14999 slots.
    n = 15000
    index = np.arange(n)
    isolated = 8.0 * (1 + np.column_stack((index % 25, index // 25 % 25, index // 625)))
    result = gpumd_results(gpumd, cwd, ("Fe",), np.zeros(n, dtype=int), isolated, 224.0, False)
    for values in result:
        np.testing.assert_array_equal(values, 0.0)

    # In a tilted T T F cell the periodic stencil spans both short directions.
    # Compare a stack of isolated layers with a one-layer run in the same box.
    layers = 600
    fractional = (np.indices((5, 5)).reshape(2, -1).T + 0.5) / 5.0
    plane = fractional @ np.array([[17.0, 0.0, 1.0], [4.0, 17.0, 0.0]]) + [0.0, 0.0, 8.0]
    stack = np.tile(plane, (layers, 1))
    stack[:, 2] += 8.0 * np.repeat(np.arange(layers), len(plane))

    def run_layers(positions):
        types = np.zeros(len(positions), dtype=int)
        write_gpumd(cwd, ("Fe",), types, positions, 4810.0, True, 1, 0)
        model = cwd / "model.xyz"
        text = model.read_text(encoding="ascii")
        orthogonal = 'Lattice="4810 0 0 0 4810 0 0 0 4810" pbc="T T T"'
        tilted = 'Lattice="17 0 1 4 17 0 0 0 4810" pbc="T T F"'
        assert orthogonal in text
        model.write_text(text.replace(orthogonal, tilted, 1), encoding="ascii")
        execute(gpumd, cwd, "gpumd.log")
        rows = np.loadtxt(cwd / "gpumd.xyz", skiprows=2, usecols=range(1, 17), ndmin=2)
        return rows[:, 3:6], rows[:, 6], rows[:, 7:].reshape(-1, 3, 3).sum(axis=0)

    force, energy, virial = run_layers(plane)
    stacked_force, stacked_energy, stacked_virial = run_layers(stack)
    np.testing.assert_allclose(stacked_force, np.tile(force, (layers, 1)), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(stacked_energy, np.tile(energy, layers), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(stacked_virial, layers * virial, rtol=0.0, atol=1e-7)
    print("MEAM sparse candidate capacity (F F F and triclinic T T F): PASS", flush=True)


def test_periodic_candidate_capacity(gpumd, root):
    cwd = root / "periodic_capacity"
    cwd.mkdir()
    (cwd / "library.meam").write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    (cwd / "parameters.meam").write_text(
        "rc=0.1\ndelr=0.01\nCmin(1,1,1)=1.1\nCmax(1,1,1)=2.0\n", encoding="ascii",
    )
    (cwd / "meam.txt").write_text("meam 1 Fe\nlibrary.meam\nparameters.meam\n", encoding="ascii")

    # The expanded box fits the coarse bound. After compression, five bins per
    # direction put all atoms in the coarse stencil and require exact counting.
    cells = 26
    spacing = 0.11
    length = cells * spacing
    positions = (np.indices((cells,) * 3).reshape(3, -1).T + 0.5) * spacing
    types = np.zeros(len(positions), dtype=int)
    write_gpumd(cwd, ("Fe",), types, 2.0 * positions, 2.0 * length, True, 1, 0)
    run_input = cwd / "run.in"
    run_input.write_text(
        run_input.read_text(encoding="ascii")
        + f"\nchange_box {-length:.17g}\ntime_step 0\nensemble nve\n"
        "dump_xyz 1 compressed.xyz precision double force potential virial\nrun 1\n",
        encoding="ascii",
    )
    execute(gpumd, cwd, "gpumd.log")
    for output in ("gpumd.xyz", "compressed.xyz"):
        # All separations exceed the pair cutoff in both configurations.
        values = np.loadtxt(cwd / output, skiprows=2, usecols=range(4, 17), ndmin=2)
        assert len(values) == len(positions)
        np.testing.assert_array_equal(values, 0.0)

    # The same legal periodic box now contains a cluster wholly within the shared cutoff.
    write_gpumd(cwd, ("Fe",), types, positions * 0.05, length, True, 1, 0)
    result = subprocess.run(
        [str(gpumd)], cwd=cwd, capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "MEAM shared neighbor search found at least" in output, output
    assert "This GPU can sort at most" in output, output
    print("MEAM periodic candidate capacity and sort limit: PASS", flush=True)


def test_empty_neighbor_list(gpumd, root):
    cwd = root / "empty_neighbor_list"
    cwd.mkdir()
    (cwd / "library.meam").write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    (cwd / "meam.txt").write_text("meam 1 Fe\nlibrary.meam\nparameters.meam\n", encoding="ascii")
    screening = "Cmin(1,1,1)=1.1\nCmax(1,1,1)=2.0\n"
    params = cwd / "parameters.meam"
    params.write_text("rc=5.0\ndelr=0.1\n" + screening, encoding="ascii")

    # Compress and expand the same system without replacing the potential instance.
    positions = np.array([[8.0, 8.0, 8.0], [14.2, 8.0, 8.0]])
    write_gpumd(cwd, ("Fe",), np.zeros(2, dtype=int), positions, 32.0, True, 1, 0)
    run_input = ["potential meam.txt"]
    box_changes = ("", "change_box -12 0 0", "change_box 12 0 0", "change_box -12 0 0")
    for stage, change in enumerate(box_changes):
        run_input.extend((
            change, "time_step 0", "ensemble nve",
            f"dump_xyz 1 stage-{stage}.xyz precision double force potential virial", "run 1",
        ))
    (cwd / "run.in").write_text("\n".join(run_input) + "\n", encoding="ascii")
    execute(gpumd, cwd, "gpumd.log")
    results = [
        np.loadtxt(cwd / f"stage-{stage}.xyz", skiprows=2, usecols=range(4, 17), ndmin=2)
        for stage in range(4)
    ]
    np.testing.assert_array_equal(results[0], 0.0)
    np.testing.assert_array_equal(results[2], 0.0)
    assert np.any(results[1][:, :3] != 0.0)
    np.testing.assert_allclose(results[3], results[1], atol=1e-12, rtol=0.0)

    # A small radius used to make initialization reserve over 16 GB for this
    # isolated system even though all separations exceed the shared cutoff.
    params.write_text("rc=0.005\ndelr=0.001\n" + screening, encoding="ascii")
    positions = np.indices((8,) * 3).reshape(3, -1).T * 3.0
    types = np.zeros(len(positions), dtype=int)
    for values in gpumd_results(gpumd, cwd, ("Fe",), types, positions, 26.0, False):
        np.testing.assert_array_equal(values, 0.0)
    print("MEAM empty neighbor list transitions and small-cutoff allocation: PASS", flush=True)


def test_descriptor_paths(gpumd, root):
    cwd = root / "descriptor_paths"
    cwd.mkdir()
    for library in ("library.meam", "library#Fe.meam", "library # Fe.meam", "#library.meam"):
        (cwd / library).write_text(FE_SCREENING_LIBRARY, encoding="ascii")
    for parameters in ("parameters.meam", "parameters#Fe.meam", "parameters # Fe.meam"):
        (cwd / parameters).write_text("rc=5.0 # cutoff\n", encoding="ascii")

    positions = np.array([[8.0, 8.0, 8.0], [10.5, 8.0, 8.0], [9.25, 9.8, 8.0]])
    types = np.zeros(len(positions), dtype=int)

    def calculate(library, parameters):
        (cwd / "meam.txt").write_text(
            f"meam 1 Fe\n# library path\n{library}\n# parameter path\n{parameters}\n",
            encoding="ascii",
        )
        return gpumd_results(gpumd, cwd, ("Fe",), types, positions, 30.0, False)

    expected = calculate("library.meam", "parameters.meam")
    for library, parameters in (
        ("library.meam # library", "parameters.meam\t# parameters"),
        ("library#Fe.meam # library", '"parameters # Fe.meam"# parameters'),
        ("'library # Fe.meam' # library", "parameters#Fe.meam # parameters"),
        ('"#library.meam"', "parameters.meam"),
    ):
        for actual, reference in zip(calculate(library, parameters), expected):
            np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0.0)
    print("MEAM descriptor paths and comments: PASS", flush=True)


def test_seven_elements(gpumd, lammps, root, source):
    cwd = root / "seven"
    cwd.mkdir()
    library, params = "library_2nn.meam", "MoCoNiVFeAlCr_2nn.meam"
    for filename in (library, params):
        shutil.copyfile(source / filename, cwd / filename)
    symbols = ("Mo", "Co", "Ni", "V", "Fe", "Al", "Cr")
    (cwd / "meam.txt").write_text(
        f"meam 7 {' '.join(symbols)}\n{library}\n{params}\n", encoding="ascii",
    )
    rng = np.random.default_rng(204)
    length = 17.7
    positions = np.indices((6,) * 3).reshape(3, -1).T * (length / 6)
    positions = (positions + rng.normal(0.0, 0.025, positions.shape)) % length
    evaluate(gpumd, lammps, cwd, "seven-element alloy", symbols, np.arange(len(positions)) % 7,
             positions, length, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpumd", type=Path, required=True)
    parser.add_argument("--lammps", type=Path, required=True)
    parser.add_argument("--potentials", type=Path)
    parser.add_argument("--lammps-potentials", type=Path)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="meam-", dir=args.work_dir) as folder:
        gpumd = args.gpumd.resolve()
        lammps = args.lammps.resolve()
        root = Path(folder)
        test_reference_lattices(gpumd, lammps, root)
        test_screening_boundaries(gpumd, lammps, root)
        test_descriptor_paths(gpumd, root)
        test_large_box_requirement(gpumd, root)
        test_sparse_candidate_capacity(gpumd, root)
        test_periodic_candidate_capacity(gpumd, root)
        test_empty_neighbor_list(gpumd, root)
        if args.potentials:
            for case in CASES:
                cwd = root / case
                cwd.mkdir()
                test_case(gpumd, lammps, args.potentials / case, cwd, case)
        if args.lammps_potentials:
            test_seven_elements(gpumd, lammps, root, args.lammps_potentials)


if __name__ == "__main__":
    main()
