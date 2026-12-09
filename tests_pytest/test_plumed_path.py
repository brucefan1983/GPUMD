"""Executable tests for the PLUMED whole-path PIMD biasing interface."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

# A zero-epsilon LJ pair leaves only the path bias in the physical half kick.
# GPUMD uses natural units internally and angstrom / fs / GPa in outputs.
_TIME_FS = 10.18051
_KB = 8.617343e-5
_HBAR = 0.06465412
_PRESSURE_GPA = 160.2177


def _require_plumed_exe():
    exe = os.environ.get("GPUMD_PLUMED_EXECUTABLE")
    if not exe:
        pytest.skip("set GPUMD_PLUMED_EXECUTABLE to the PLUMED-enabled GPU executable")
    return Path(exe).resolve()


def _run(
    exe,
    directory,
    p,
    lam,
    k0,
    k1,
    centroid=False,
    opposite=False,
    ensemble=None,
    volume=False,
    cell="20 0 0 0 20 0 0 0 20",
    pbc="T T T",
    atoms=None,
):
    directory.mkdir()
    (directory / "model.xyz").write_text(
        f'2\nLattice="{cell}" pbc="{pbc}" '
        "Properties=species:S:1:pos:R:3:mass:R:1\n"
        + (atoms or "H 19.8 5 5 1\nH 0.6 5.2 5.3 1\n")
    )
    (directory / "lj.txt").write_text("lj 1 H\n0 1 3\n")
    ens = f"ensemble pimd {p} 300 300 100\n"
    mode = "coordinate_mean" if centroid else f"cv_mean path_contraction {lam}"
    (directory / "run.in").write_text(
        "potential lj.txt\nvelocity 300 seed 5864\ntime_step 0.25\n"
        + ens
        + "run 80\n"
        + (ens if ensemble is None else f"ensemble {ensemble}\n")
        + f"plumed graph.dat 1 0 path_integral {mode}\n"
        + "dump_thermo 1\ndump_beads 1 1 1\nrun 1\n"
    )
    copies = 1 if centroid else p
    nopbc = " NOPBC" if pbc == "F F F" else ""
    graph = ["UNITS LENGTH=A TIME=fs ENERGY=eV"]
    for b in range(copies):
        graph.append(
            f"d{b}: DISTANCE ATOMS={2 * b + 1},{2 * b + 2}"
            + (" COMPONENTS" if opposite else "")
            + nopbc
        )
    graph += [
        "s: COMBINE ARG="
        + ",".join("d" + str(b) + (".x" if opposite else "") for b in range(copies))
        + " COEFFICIENTS="
        + (",".join([str(1 / copies)] * copies) if not opposite else "0.5,-0.5")
        + " PERIODIC=NO",
        f"b: MOVINGRESTRAINT ARG=s STEP0=0 AT0={int(opposite)} KAPPA0={k0} "
        f"STEP1=1 AT1={int(opposite)} KAPPA1={k1}",
        "PRINT ARG=s,b.bias FILE=CV STRIDE=1 FMT=%24.16e",
    ]
    if volume:
        graph += [
            "v: VOLUME",
            f"bv: MOVINGRESTRAINT ARG=v STEP0=0 AT0=7999 KAPPA0=0 STEP1=1 AT1=7999 KAPPA1={0.001 * k1}",
        ]
    (directory / "graph.dat").write_text("\n".join(graph) + "\n")
    log = subprocess.run([str(exe)], cwd=directory, capture_output=True, text=True)
    assert log.returncode == 0, (log.stdout + log.stderr)[-3000:]
    x = np.stack(
        [
            np.loadtxt(directory / f"beads_dump_{b}.xyz", skiprows=2, usecols=range(1, 10))
            for b in range(p)
        ]
    )
    return (
        x[:, :, :3],
        x[:, :, 3:6],
        x[:, :, 6:],
        np.loadtxt(directory / "CV")[:, 1:],
        np.loadtxt(directory / "thermo.out"),
    )


def _field(r, lam, k, length=20.0, periodic=True):
    # Image each atom's ring around bead 0, then evaluate the bond CV.
    dx = r - r[:1]
    if periodic:
        dx -= length * np.rint(dx / length)
    c = r[:1] + dx.mean(axis=0)
    q = c + lam * (r[:1] + dx - c)
    bond = q[:, 1] - q[:, 0]
    if periodic:
        bond -= length * np.rint(bond / length)
    s = np.linalg.norm(bond, axis=1).mean()
    return s, 0.5 * k * s * s


def _fd_stress_centroid(r, lam, k, h0, volume_k=0.0):
    """Finite-difference symmetric centroid-scaling stress tensor in Voigt GPa."""
    inv_h0 = np.linalg.inv(h0)

    def mic(x, h, inv_h):
        s = x @ inv_h.T
        return (s - np.rint(s)) @ h.T

    u = mic(r - r[:1], h0, inv_h0)
    c = r[:1] + u.mean(axis=0)
    u_int = u - u.mean(axis=0)

    def energy(strain):
        h = (np.eye(3) + strain) @ h0
        inv_h = np.linalg.inv(h)
        q = c @ (np.eye(3) + strain).T + lam * u_int
        bond = mic(q[:, 1] - q[:, 0], h, inv_h)
        e = 0.5 * k * np.linalg.norm(bond, axis=1).mean() ** 2
        if volume_k:
            e += 0.5 * volume_k * (np.linalg.det(h) - 7999.0) ** 2
        return e

    vol = np.linalg.det(h0)
    h_eps = 1e-6
    voigt_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    out = np.empty(6)
    for idx, (i, j) in enumerate(voigt_pairs):
        eps = np.zeros((3, 3))
        eps[i, j] = eps[j, i] = h_eps if i == j else 0.5 * h_eps
        out[idx] = -(energy(eps) - energy(-eps)) / (2.0 * h_eps * vol) * _PRESSURE_GPA
    return out


def _case(exe, d, p, lam, centroid=False):
    z = _run(exe, d / "zero", p, lam, 0, 0, centroid)
    a = _run(exe, d / "load", p, lam, 0, 2, centroid)
    # At step zero neither run has a bias, so step-1 coordinates must match.
    np.testing.assert_array_equal(a[0], z[0])
    # Potential energy in thermo.out excludes the PLUMED bias energy.
    np.testing.assert_array_equal(a[4][2], z[4][2])

    r = z[0]
    s, bias = _field(r, lam, 2)
    np.testing.assert_allclose(a[3][-1], [s, bias], rtol=3e-6, atol=2e-6)

    loads = []
    for h in (1e-4, 1e-5, 1e-6):
        load = np.empty_like(r)
        for idx in np.ndindex(r.shape):
            x = r.copy()
            x[idx] += h
            plus = _field(x, lam, 2)[1]
            x[idx] -= 2 * h
            minus = _field(x, lam, 2)[1]
            load[idx] = -p * (plus - minus) / (2 * h)
        loads.append(load)
    np.testing.assert_allclose(loads[0], loads[2], atol=1e-7, rtol=2e-6)
    load = loads[1]

    # Bead forces include the pulled-back whole-path bias force.
    np.testing.assert_allclose(a[2], load, atol=2e-6, rtol=5e-5)

    # Centroid-virial kinetic energy includes -(1/(2P)) sum (r_b - c) . F_b.
    dx = r - r[:1]
    dx -= 20.0 * np.rint(dx / 20.0)
    u_int = dx - dx.mean(axis=0, keepdims=True)
    expected_dke = -0.5 * float(np.sum(u_int * load)) / p
    if centroid or lam == 0.0:
        assert abs(expected_dke) < 1e-12
        np.testing.assert_allclose(a[4][1], z[4][1], atol=1e-12, rtol=0.0)
    else:
        np.testing.assert_allclose(a[4][1] - z[4][1], expected_dke, atol=1e-6, rtol=2e-4)

    # Stress columns (sxx, syy, szz, syz, sxz, sxy) include the centroid-scaling bias stress.
    expected_dstress = _fd_stress_centroid(r, lam, 2, np.diag([20.0, 20.0, 20.0]))
    np.testing.assert_allclose(a[4][3:9] - z[4][3:9], expected_dstress, atol=1e-6, rtol=2e-4)

    dt = 0.25
    omega = p * _KB * 300 / _HBAR
    # The final Langevin half step damps Fourier modes. Identical noise cancels.
    damping = np.exp(-dt / _TIME_FS * omega * np.sin(np.pi * np.arange(p) / p))
    damping[0] = np.exp(-0.5 / 100)
    predicted = (
        np.fft.ifft(np.fft.fft(load, axis=0) * damping[:, None, None], axis=0).real
        * dt
        / (2 * _TIME_FS**2)
    )
    np.testing.assert_allclose(a[1] - z[1], predicted, atol=2e-8, rtol=5e-5)

    # A nonzero initial bias must also enter compute1 via setup_force.
    initial = _run(exe, d / "initial", p, lam, 2, 0, centroid)
    assert np.max(abs(initial[0] - z[0])) > 1e-5


@pytest.mark.parametrize(
    "p,lam,centroid",
    [(p, l, False) for p in (2, 4) for l in (0.0, 0.5, 1.0)] + [(4, 0.0, True)],
)
def test_fixed_path_bias(tmp_path, p, lam, centroid):
    exe = _require_plumed_exe()
    _case(exe, tmp_path, p, lam, centroid)


def test_opposite_internal_load(tmp_path):
    exe = _require_plumed_exe()
    z = _run(exe, tmp_path / "zero", 2, 1.0, 0.0, 0.0, opposite=True)
    b = _run(exe, tmp_path / "load", 2, 1.0, 0.0, 2.0, opposite=True)
    delta = b[1] - z[1]
    np.testing.assert_allclose(delta.mean(axis=0), 0.0, atol=1e-8)
    np.testing.assert_allclose(delta[:, :, 1:], 0.0, atol=1e-8)
    # 2-bead signed mean of the x-component of the bond. Only k=1 responds.
    s = b[3][-1, 0]
    f_internal = 2.0 * (1.0 - s)
    expected_force = np.zeros_like(b[2])
    expected_force[0, 0, 0] = -f_internal
    expected_force[0, 1, 0] = f_internal
    expected_force[1, 0, 0] = f_internal
    expected_force[1, 1, 0] = -f_internal
    np.testing.assert_allclose(b[2], expected_force, rtol=2e-5, atol=2e-8)

    expected = (
        f_internal * (0.25 / (2 * _TIME_FS**2)) * np.exp(-0.25 / _TIME_FS * (2 * _KB * 300 / _HBAR))
    )
    np.testing.assert_allclose(delta[:, 1, 0], [expected, -expected], rtol=2e-5, atol=2e-8)

    dx = z[0] - z[0][:1]
    dx -= 20.0 * np.rint(dx / 20.0)
    u_int = dx - dx.mean(axis=0, keepdims=True)
    expected_dke = -0.5 * float(np.sum(u_int * expected_force)) / 2.0
    np.testing.assert_allclose(b[4][1] - z[4][1], expected_dke, rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("p,lam", [(2, 0.0), (4, 0.5), (2, 1.0)])
@pytest.mark.parametrize("family", ["eco", "rpmd", "trpmd"])
def test_path_ensemble_kick(tmp_path, family, p, lam):
    exe = _require_plumed_exe()
    ens = f"pimd {p} 300 300 100 eco 3500" if family == "eco" else f"{family} {p}"
    z = _run(exe, tmp_path / "zero", p, lam, 0, 0, ensemble=ens)
    a = _run(exe, tmp_path / "load", p, lam, 0, 2, ensemble=ens)
    np.testing.assert_array_equal(z[0], a[0])
    r = z[0]
    h = 1e-5
    load = np.empty_like(r)
    for i in np.ndindex(r.shape):
        x = r.copy()
        x[i] += h
        plus = _field(x, lam, 2)[1]
        x[i] -= 2 * h
        load[i] = -p * (plus - _field(x, lam, 2)[1]) / (2 * h)
    np.testing.assert_allclose(a[3][-1], _field(r, lam, 2), atol=2e-6)
    np.testing.assert_allclose(a[2], load, atol=2e-6, rtol=5e-5)
    delta = (a[1] - z[1]) * 2 * _TIME_FS**2 / 0.25
    if family == "eco":
        np.testing.assert_allclose(delta.mean(0), load.mean(0) * np.exp(-0.5 / 100), atol=3e-5)
    else:
        damping = (
            np.ones(p)
            if family == "rpmd"
            else np.exp(-0.25 / _TIME_FS * p * _KB * 300 / _HBAR * np.sin(np.pi * np.arange(p) / p))
        )
        impulse = np.fft.ifft(np.fft.fft(load, axis=0) * damping[:, None, None], axis=0).real
        np.testing.assert_allclose(delta, impulse, atol=3e-5)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_isotropic_centroid_strain(tmp_path, lam):
    exe = _require_plumed_exe()
    p = 4
    fixed = _run(exe, tmp_path / "fixed", p, lam, 0, 0)
    ens = f"pimd {p} 300 300 100 0 10 20"
    zero = _run(exe, tmp_path / "zero", p, lam, 0, 0, ensemble=ens, volume=True)
    load = _run(exe, tmp_path / "load", p, lam, 0, 2, ensemble=ens, volume=True)
    r = fixed[0]
    dx = r - r[:1]
    dx -= 20.0 * np.rint(dx / 20.0)
    c = r[:1] + dx.mean(0)

    def energy(e):
        L = 20.0 * (1.0 + e)
        q = c * (1.0 + e) + lam * (dx - dx.mean(0))
        d = q[:, 1] - q[:, 0]
        d -= L * np.rint(d / L)
        return np.linalg.norm(d, axis=1).mean() ** 2 + 0.001 * (L**3 - 7999.0) ** 2

    h = 1e-6
    pressure = -(energy(h) - energy(-h)) / (2.0 * h * 3.0 * 20.0**3)
    measured = (load[4][9] - zero[4][9]) / 20.0 * (3.0 * 20.0 * 10.0) / _PRESSURE_GPA
    np.testing.assert_allclose(measured, pressure, rtol=5e-5, atol=2e-9)
    # Also confirm the reported isotropic stress in thermo.out matches.
    reported_p = (load[4][3:6].mean() - zero[4][3:6].mean()) / _PRESSURE_GPA
    np.testing.assert_allclose(reported_p, pressure, rtol=5e-5, atol=2e-9)


@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_path_tensor_strain(tmp_path, triclinic, lam):
    """Differentiate a periodic bond and volume restraint under centroid strain."""
    exe = _require_plumed_exe()
    cell = "20 0 0 2 20 0 -1 3 20" if triclinic else "20 0 0 0 20 0 0 0 20"
    h0 = np.fromstring(cell, sep=" ").reshape(3, 3).T
    n = 6 if triclinic else 3
    params = " ".join(["0"] * n + ["10"] * n + ["20"])
    ens = "pimd 4 300 300 100 " + params
    fixed = _run(exe, tmp_path / "fixed", 4, lam, 0, 0, cell=cell)
    zero = _run(exe, tmp_path / "zero", 4, lam, 0, 0, ensemble=ens, volume=True, cell=cell)
    loaded = _run(exe, tmp_path / "loaded", 4, lam, 0, 2, ensemble=ens, volume=True, cell=cell)

    expected_stress = _fd_stress_centroid(fixed[0], lam, 2.0, h0, volume_k=0.002)
    np.testing.assert_allclose(
        loaded[4][3:9] - zero[4][3:9], expected_stress, rtol=2e-4, atol=5e-7
    )

    measured = (loaded[4][9:] - zero[4][9:]).reshape(3, 3).T @ np.linalg.inv(h0)
    measured *= 3.0 * 20.0 * 10.0
    # Voigt order in expected_stress: xx, yy, zz, yz, xz, xy.
    expected_mat = np.array(
        [
            [expected_stress[0], expected_stress[5], expected_stress[4]],
            [expected_stress[5], expected_stress[1], expected_stress[3]],
            [expected_stress[4], expected_stress[3], expected_stress[2]],
        ]
    )
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)][:n]:
        np.testing.assert_allclose(measured[i, j], expected_mat[i, j], rtol=2e-4, atol=5e-7)


@pytest.mark.parametrize(
    "ens",
    [
        "pimd 4 300 300 100",
        "pimd 4 300 300 100 eco 3500",
        "rpmd 4",
        "trpmd 4",
        "pimd 4 300 350 100",
        "pimd_scr 4 300 300 100 0 100 1000",
        "pimd_scr 4 300 300 100 0 0 0 100 110 120 1000",
        "pimd_scr 4 300 300 100 0 0 0 0 0 0 100 110 120 90 80 70 1000",
    ],
)
def test_zero_bias_matches_native(tmp_path, ens):
    exe = _require_plumed_exe()
    _run(exe, tmp_path / "inputs", 4, 0.5, 0, 0, ensemble=ens)
    for arm in ["native", "coupled"]:
        d = tmp_path / arm
        d.mkdir()
        for f in ["lj.txt", "model.xyz", "graph.dat"]:
            shutil.copyfile(tmp_path / "inputs" / f, d / f)
        s = (tmp_path / "inputs/run.in").read_text().replace("run 1\n", "run 32\n")
        if arm == "native":
            s = "\n".join(l for l in s.splitlines() if not l.startswith("plumed ")) + "\n"
        (d / "run.in").write_text(s)
        subprocess.run([str(exe)], cwd=d, check=True, capture_output=True)
    for f in ["thermo.out"] + [f"beads_dump_{b}.xyz" for b in range(4)]:
        assert (tmp_path / "native" / f).read_bytes() == (tmp_path / "coupled" / f).read_bytes()


def test_rpmd_restrained_energy_refinement(tmp_path):
    exe = _require_plumed_exe()
    errors = []
    for n, dt in enumerate([0.5, 0.125]):
        d = tmp_path / str(n)
        _run(exe, d, 4, 0.5, 2, 2, ensemble="rpmd 4")
        s = (d / "run.in").read_text().replace("ensemble rpmd", f"time_step {dt}\nensemble rpmd")
        (d / "run.in").write_text(s.replace("run 1\n", f"run {int(10 / dt)}\n"))
        for f in [*d.glob("beads_dump*.xyz"), d / "CV", d / "thermo.out"]:
            f.unlink()
        subprocess.run([str(exe)], cwd=d, check=True, capture_output=True)
        xyz = []
        for b in range(4):
            rows = (d / f"beads_dump_{b}.xyz").read_text().splitlines()
            xyz.append(
                [
                    [[float(v) for v in row.split()[1:7]] for row in rows[j + 2 : j + 4]]
                    for j in range(0, len(rows), 4)
                ]
            )
        a = np.array(xyz)
        dr = a[:, :, :, :3] - np.roll(a[:, :, :, :3], 1, axis=0)
        dr -= 20.0 * np.rint(dr / 20.0)
        kin = (a[:, :, :, 3:] * _TIME_FS) ** 2
        spring = (4 * _KB * 300 / _HBAR) ** 2 * dr**2
        energy = 0.5 * (kin + spring).sum(axis=(2, 3)).mean(0) + np.loadtxt(d / "CV")[1:, 2]
        errors.append(np.ptp(energy))
    assert errors[1] < 0.25 * errors[0], errors


def test_scr_pressure_noise(tmp_path):
    # Ideal gas, B=0: the native update gives a known conditional Gaussian volume scale.
    exe = _require_plumed_exe()
    d = tmp_path / "scr"
    _run(exe, d, 4, 0.5, 0, 0, ensemble="pimd_scr 4 300 300 100 0 100 1000")
    s = (d / "run.in").read_text().replace("run 1\n", "run 2048\n").replace("dump_beads 1 1 1\n", "")
    (d / "run.in").write_text(s)
    (d / "thermo.out").unlink()
    subprocess.run([str(exe)], cwd=d, check=True, capture_output=True)
    th = np.loadtxt(d / "thermo.out")
    L = th[:, 9]
    prev = np.r_[20.0, L[:-1]]
    vol = prev**3
    g = _PRESSURE_GPA / (3.0 * 100.0 * 1000.0)
    kbt = _KB * 300.0
    z = (L / prev - 1.0 - g * 2.0 * kbt / vol) / np.sqrt(2.0 * g * kbt / (3.0 * vol))
    assert abs(np.mean(z)) < 0.1 and abs(np.var(z) - 1.0) < 0.15


@pytest.mark.parametrize("angle,shift", [(0.0, (0, 0, 0)), (0.46, (3.2, -4.1, 1.7))])
def test_skew_path_image_invariance(tmp_path, angle, shift):
    """Compare the CV with a lattice-coordinate reference in a rotated triclinic cell."""
    exe = _require_plumed_exe()
    rot = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    cell = np.array([[20.0, 0.0, 0.0], [2.0, 20.0, 0.0], [-1.0, 3.0, 20.0]]) @ rot.T
    xyz = (np.array([[0.99, 0.25, 0.25], [0.03, 0.26, 0.265]]) @ cell) + shift
    atoms = "".join("H " + " ".join(str(v) for v in r) + " 1\n" for r in xyz)
    r, _, _, cv, _ = _run(
        exe, tmp_path / "run", 4, 0.5, 0, 2, cell=" ".join(map(str, cell.flat)), atoms=atoms
    )

    def mic(x):
        s = x @ np.linalg.inv(cell)
        return (s - np.rint(s)) @ cell

    u = mic(r - r[:1])
    c = r[:1] + u.mean(0)
    q = c + 0.5 * (u - u.mean(0))
    d = np.linalg.norm(mic(q[:, 1] - q[:, 0]), axis=1).mean()
    np.testing.assert_allclose(cv[-1], [d, d * d], atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("centroid,lam", [(True, 0.0), (False, 0.5)])
def test_open_box_fixed_cell_path_bias(tmp_path, centroid, lam):
    """Verify fixed-cell path bias works in a fully nonperiodic box."""
    exe = _require_plumed_exe()
    atoms = "H 5.0 5.0 5.0 1\nH 6.2 5.2 5.3 1\n"
    z = _run(exe, tmp_path / "zero", 4, lam, 0, 0, centroid=centroid, pbc="F F F", atoms=atoms)
    a = _run(exe, tmp_path / "load", 4, lam, 0, 2, centroid=centroid, pbc="F F F", atoms=atoms)
    np.testing.assert_array_equal(a[0], z[0])
    r = z[0]
    h = 1e-5
    load = np.empty_like(r)
    for idx in np.ndindex(r.shape):
        x = r.copy()
        x[idx] += h
        plus = _field(x, lam, 2, periodic=False)[1]
        x[idx] -= 2 * h
        minus = _field(x, lam, 2, periodic=False)[1]
        load[idx] = -4 * (plus - minus) / (2 * h)
    np.testing.assert_allclose(a[3][-1], _field(r, lam, 2, periodic=False), rtol=3e-6, atol=2e-6)
    np.testing.assert_allclose(a[2], load, rtol=5e-5, atol=2e-6)


def test_backward_compatibility_without_path_integral(tmp_path):
    """Preserve existing classical-MD and analysis-only PIMD PLUMED inputs."""
    exe = _require_plumed_exe()

    # 1. Classical MD with biased PLUMED restraint.
    for arm, kappa in [("unbiased", 0.0), ("biased", 2.0)]:
        d = tmp_path / f"classical_{arm}"
        d.mkdir()
        (d / "model.xyz").write_text(
            '2\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
            "Properties=species:S:1:pos:R:3:mass:R:1\nH 5 5 5 1\nH 6 5 5 1\n"
        )
        (d / "lj.txt").write_text("lj 1 H\n0 1 3\n")
        (d / "graph.dat").write_text(
            "UNITS LENGTH=A TIME=fs ENERGY=eV\n"
            "d: DISTANCE ATOMS=1,2\n"
            f"b: RESTRAINT ARG=d AT=1.5 KAPPA={kappa}\n"
            "PRINT ARG=d,b.bias FILE=CV STRIDE=1 FMT=%24.16e\n"
        )
        (d / "run.in").write_text(
            "potential lj.txt\nvelocity 300 seed 123\ntime_step 0.25\n"
            "ensemble nvt_bdp 300 300 100\nplumed graph.dat 1 0\ndump_thermo 1\nrun 4\n"
        )
        res = subprocess.run([str(exe)], cwd=d, capture_output=True, text=True)
        assert res.returncode == 0, (res.stdout + res.stderr)[-2000:]
    cv_u = np.loadtxt(tmp_path / "classical_unbiased/CV")
    cv_b = np.loadtxt(tmp_path / "classical_biased/CV")
    assert np.max(np.abs(cv_b[:, 1] - cv_u[:, 1])) > 1e-5

    # 2. Analysis-only PIMD without path_integral (both interval=1 and interval=2).
    for interval in (1, 2):
        d = tmp_path / f"pimd_analysis_{interval}"
        d.mkdir()
        (d / "model.xyz").write_text(
            '2\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
            "Properties=species:S:1:pos:R:3:mass:R:1\nH 5 5 5 1\nH 6 5 5 1\n"
        )
        (d / "lj.txt").write_text("lj 1 H\n0 1 3\n")
        (d / "graph.dat").write_text(
            "UNITS LENGTH=A TIME=fs ENERGY=eV\n"
            "d: DISTANCE ATOMS=1,2\n"
            "PRINT ARG=d FILE=CV STRIDE=1 FMT=%24.16e\n"
        )
        (d / "run.in").write_text(
            "potential lj.txt\nvelocity 300 seed 123\ntime_step 0.25\n"
            f"ensemble pimd 4 300 300 100\nplumed graph.dat {interval} 0\nrun 4\n"
        )
        res = subprocess.run([str(exe)], cwd=d, capture_output=True, text=True)
        assert res.returncode == 0, (res.stdout + res.stderr)[-2000:]
        cv = np.loadtxt(d / "CV", ndmin=2)
        assert np.isfinite(cv).all() and len(cv) >= 2


@pytest.mark.parametrize(
    "pbc,extra_xyz,ensemble,extra_run,plumed_line,graph_text,diagnostic",
    [
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 2 0 path_integral cv_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "interval 1",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral cv_mean path_contraction 1.2",
            "d: DISTANCE ATOMS=1,2\n",
            "[0,1]",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral cv_mean path_contraction nan",
            "d: DISTANCE ATOMS=1,2\n",
            "[0,1]",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral unknown",
            "d: DISTANCE ATOMS=1,2\n",
            "coordinate_mean or cv_mean",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 2 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "0 or 1",
        ),
        (
            "T T T",
            "",
            "nvt_bdp 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "PIMD-family",
        ),
        (
            "F F F",
            "",
            "pimd 4 300 300 100 0 0 0 100 100 100 20",
            "",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2 NOPBC\n",
            "fully periodic",
        ),
        (
            "T T F",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "fully periodic or nonperiodic",
        ),
        (
            "T T T",
            ":group:I:1",
            "pimd 2 300 300 100",
            "fix 0\n",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "unconstrained PIMD",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "deform 1e-3 1 0 0\n",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "deform implementation only supports",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "plumed graph.dat 1 0 path_integral coordinate_mean\n",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "d: DISTANCE ATOMS=1,2\n",
            "multiple plumed",
        ),
        (
            "T T T",
            "",
            "pimd 2 300 300 100",
            "",
            "plumed graph.dat 1 0 path_integral coordinate_mean",
            "e: ENERGY\nPRINT ARG=e FILE=CV STRIDE=1\n",
            "energy-dependent",
        ),
    ],
)
def test_path_rejects_unsupported_inputs(
    tmp_path, pbc, extra_xyz, ensemble, extra_run, plumed_line, graph_text, diagnostic
):
    exe = _require_plumed_exe()
    group_val = " 0" if extra_xyz else ""
    (tmp_path / "model.xyz").write_text(
        f'2\nLattice="20 0 0 0 20 0 0 0 20" pbc="{pbc}" '
        f"Properties=species:S:1:pos:R:3{extra_xyz}\n"
        f"H 5 5 5{group_val}\nH 6 5 5{group_val}\n"
    )
    (tmp_path / "lj.txt").write_text("lj 1 H\n0 1 3\n")
    (tmp_path / "graph.dat").write_text(graph_text)
    (tmp_path / "run.in").write_text(
        "potential lj.txt\nvelocity 300 seed 2413\ntime_step 0.25\n"
        f"ensemble {ensemble}\n{extra_run}{plumed_line}\nrun 2\n"
    )
    result = subprocess.run([str(exe)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert diagnostic in result.stderr + result.stdout


def test_native_plumed_restart_flag_forwarded(tmp_path):
    """Verify if_restart=1 is forwarded to PLUMED in path_integral mode."""
    exe = _require_plumed_exe()
    d = tmp_path / "restart"
    d.mkdir()
    (d / "model.xyz").write_text(
        '2\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
        "Properties=species:S:1:pos:R:3:mass:R:1\nH 5 5 5 1\nH 6 5 5 1\n"
    )
    (d / "lj.txt").write_text("lj 1 H\n0 1 3\n")
    (d / "graph.dat").write_text(
        "UNITS LENGTH=A TIME=fs ENERGY=eV\n"
        "d0: DISTANCE ATOMS=1,2\nd1: DISTANCE ATOMS=3,4\n"
        "s: COMBINE ARG=d0,d1 COEFFICIENTS=0.5,0.5 PERIODIC=NO\n"
        "b: RESTRAINT ARG=s AT=1.0 KAPPA=2.0\n"
        "PRINT ARG=s,b.bias FILE=CV STRIDE=1 FMT=%24.16e\n"
    )
    base_in = (
        "potential lj.txt\nvelocity 300 seed 77\ntime_step 0.25\n"
        "ensemble pimd 2 300 300 100\n"
        "plumed graph.dat 1 {restart} path_integral cv_mean path_contraction 0.5\n"
        "run 2\n"
    )
    (d / "run.in").write_text(base_in.format(restart=0))
    r0 = subprocess.run([str(exe)], cwd=d, capture_output=True, text=True)
    assert r0.returncode == 0, (r0.stdout + r0.stderr)[-2000:]
    n0 = len(np.loadtxt(d / "CV", ndmin=2))
    assert n0 == 3

    (d / "run.in").write_text(base_in.format(restart=1))
    r1 = subprocess.run([str(exe)], cwd=d, capture_output=True, text=True)
    assert r1.returncode == 0, (r1.stdout + r1.stderr)[-2000:]
    n1 = len(np.loadtxt(d / "CV", ndmin=2))
    assert n1 == 2 * n0
    assert not (d / "bck.0.CV").exists()
