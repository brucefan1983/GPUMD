"""Basic single-GPU integration tests for replica dynamics (multi_replica in gpumd).

Run with pytest from tests/pytest/, or directly with python3 tests/pytest/test_replica.py.
Set GPUMD to select another gpumd executable; see "Replica dynamics" in README.md.
"""

import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "replica"
REGRESSION = ROOT / "tests/regression/gpumd/fixtures"
BINARY = Path(os.environ.get("GPUMD", ROOT / "src/gpumd")).resolve()
WORKDIR = os.environ.get("REPLICA_TEST_WORKDIR")
ENV = dict(os.environ)
# Keep a user-selected GPU (including UUIDs) while testing multiple streams on it.
for device_variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
    ENV[device_variable] = ENV.get(device_variable, "0").split(",", 1)[0].strip()
# Batched integration is chosen automatically unless a test forces it.
ENV.pop("GPUMD_REPLICA_BATCH", None)


def write_pbte_model(directory, charge):
    example = "qnep_train" if charge else "nep_train"
    text = (ROOT / f"examples/{example}/nep.txt").read_text()
    (directory / "nep.txt").write_text(text.replace("cutoff 8 4 73 8", "cutoff 8 4 80 10", 1))


def metadata(directory, mode):
    state = {"bdp_rng": {}}
    for line in (directory / f"{mode}_restart.meta").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = line.split(maxsplit=1)
        if key == "bdp_rng":
            replica, rng = value.split(maxsplit=1)
            replica = int(replica)
            if replica in state["bdp_rng"]:
                raise AssertionError(f"Repeated bdp_rng for replica {replica}")
            state["bdp_rng"][replica] = rng
        else:
            if key in state:
                raise AssertionError(f"Repeated restart key: {key}")
            state[key] = value
    if set(state["bdp_rng"]) != set(range(int(state["replicas"]))):
        raise AssertionError("Missing or unexpected replica RNG state")
    return state


def data_rows(path):
    return [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def events(directory):
    return data_rows(directory / "prd_events.out")


class ReplicaRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.is_file():
            raise RuntimeError(
                f"gpumd executable not found: {BINARY}. "
                "Run make -C src gpumd or set GPUMD."
            )

    def setUp(self):
        if WORKDIR:
            parent = Path(WORKDIR).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            self.root = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=parent))
            print(f"\nRetained test files: {self.root}", flush=True)
        else:
            temporary = tempfile.TemporaryDirectory(prefix="gpumd-replica-test-")
            self.addCleanup(temporary.cleanup)
            self.root = Path(temporary.name)

    def prepare(self, name, charge=False, free=False):
        directory = self.root / name
        directory.mkdir()
        if free:
            # Zero forces make the event clock predictable with weak BDP coupling.
            for filename in ("model.xyz", "nep.txt"):
                shutil.copyfile(FIXTURES / filename, directory / filename)
        else:
            shutil.copyfile(
                ROOT / "examples/gpumd_static_qnep/model.xyz", directory / "model.xyz"
            )
            write_pbte_model(directory, charge)
        return directory

    def prepare_large(self, name, charge=False, repeat=2):
        """repeat x repeat x repeat supercell of the PbTe example (2000 atoms for repeat 2,
        triclinic, thickness about 38 A) so that the NEP or qNEP model uses the large-box
        path, which batched integration requires."""
        directory = self.root / name
        directory.mkdir()
        lines = (ROOT / "examples/gpumd_static_qnep/model.xyz").read_text().splitlines()
        number = int(lines[0])
        lattice = [float(v) for v in lines[1].split('Lattice="')[1].split('"')[0].split()]
        a, b, c = lattice[0:3], lattice[3:6], lattice[6:9]
        atoms = []
        for i in range(repeat):
            for j in range(repeat):
                for k in range(repeat):
                    shift = [i * a[d] + j * b[d] + k * c[d] for d in range(3)]
                    for row in lines[2:2 + number]:
                        tokens = row.split()
                        atoms.append((tokens[0], [float(tokens[1 + d]) + shift[d] for d in range(3)]))
        header = " ".join(f"{repeat * v!r}" for v in lattice)
        with open(directory / "model.xyz", "w") as output:
            output.write(f"{len(atoms)}\n")
            output.write(f'pbc="T T T" Lattice="{header}" Properties=species:S:1:pos:R:3\n')
            for symbol, position in atoms:
                output.write(f"{symbol} {position[0]!r} {position[1]!r} {position[2]!r}\n")
        write_pbte_model(directory, charge)
        return directory

    def copy_restart(self, source, name, mode):
        directory = self.root / name
        directory.mkdir()
        for filename in ("model.xyz", "nep.txt"):
            shutil.copyfile(source / filename, directory / filename)
        for path in source.glob(f"{mode}_*restart*"):
            shutil.copyfile(path, directory / path.name)
        return directory

    def assert_files_identical(self, first, second, names):
        for name in names:
            self.assertEqual(
                (first / name).read_bytes(), (second / name).read_bytes(),
                f"{name} differs between {first.name} and {second.name}")

    def restart_files(self, directory, mode):
        return sorted(path.name for path in directory.glob(f"{mode}_*restart*"))

    def assert_restart_state(self, directory, mode, steps):
        state = metadata(directory, mode)
        step_key = "completed_steps" if mode == "remd" else "completed_dynamics_steps"
        self.assertEqual(int(state[step_key]), steps)
        replicas = int(state["replicas"])
        if mode == "remd":
            mapping = list(map(int, state["replica_to_temperature"].split()))
            inverse = list(map(int, state["temperature_to_replica"].split()))
            self.assertEqual(sorted(mapping), list(range(replicas)))
            self.assertEqual(sorted(inverse), list(range(replicas)))
            self.assertEqual([inverse[label] for label in mapping], list(range(replicas)))
            self.assertEqual(int(state["exchange_count"]), steps // int(state["exchange_interval"]))
            temperatures = list(map(float, state["temperatures"].split()))
        else:
            self.assertGreaterEqual(int(state["clock"]), steps)
            self.assertIn(state["phase"], ("dephase", "parallel", "correlation"))
        for replica in range(replicas):
            lines = (directory / f"{mode}_replica_{replica}_restart.xyz").read_text().splitlines()
            self.assertEqual(len(lines), int(lines[0]) + 2)
            fields = dict(field.split("=", 1) for field in shlex.split(lines[1]))
            self.assertEqual(fields["Properties"], "species:S:1:pos:R:3:mass:R:1:vel:R:3")
            self.assertEqual(fields["replica_mode"], mode)
            self.assertEqual(int(fields["replica"]), replica)
            if mode == "remd":
                self.assertEqual(int(fields["restart_step"]), steps)
                self.assertEqual(int(fields["temperature_label"]), mapping[replica])
                self.assertEqual(float(fields["target_temperature"]), temperatures[mapping[replica]])
                self.assertTrue(math.isfinite(float(fields["potential_energy"])))
            else:
                self.assertEqual(int(fields["dynamics_step"]), steps)
                self.assertEqual(int(fields["clock_step"]), int(state["clock"]))
            for row in lines[2:]:
                values = row.split()
                self.assertEqual(len(values), 8)
                self.assertTrue(all(math.isfinite(float(value)) for value in values[1:]))
                self.assertGreater(float(values[4]), 0)
        return state

    def run_md(self, directory, mode, steps, options, kspace="", resume=False,
               coupling=100, expected_error=None, batch=None, dump="", binary=BINARY, dump_interval=1,
               potential="nep.txt", time_step=1, extra="", output_threads=None):
        final_temperature = 400 if mode == "remd" else 300
        restart = f" resume {mode}" if resume else ""
        commands = (
            f"potential {potential}\ntime_step {time_step}\n"
            f"ensemble nvt_bdp 300 {final_temperature} {coupling}\n"
            f"multi_replica {mode} {options}{restart}\n"
        )
        if extra:
            commands += extra + "\n"
        if kspace:
            commands += f"kspace {kspace}\n"
        if dump:
            commands += f"dump_xyz -1 0 {dump_interval} trajectory.xyz {dump}\n"
        (directory / "run.in").write_text(commands + f"run {steps}\n")
        env = dict(ENV)
        if batch is not None:
            env["GPUMD_REPLICA_BATCH"] = str(batch)
        if output_threads is not None:
            env["GPUMD_OUTPUT_THREADS"] = str(output_threads)
        result = subprocess.run(
            [str(binary)], cwd=directory, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120, env=env,
        )
        (directory / "run.log").write_text(result.stdout)
        if expected_error:
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn(expected_error, result.stdout)
        else:
            self.assertEqual(result.returncode, 0, result.stdout)
        return result

    def prd_options(self, correlation=0, distance=0.15, interval=4):
        return (
            f"replicas 3 event {interval} dephase 0 correlate {correlation} "
            f"distance {distance} quench 0.001 2000"
        )

    def test_prd_quench_last_update(self):
        options = "replicas 2 event 1 dephase 0 correlate 0 distance 1 quench"
        potential = REGRESSION / "potentials/neighbor_alias_lj.txt"
        directory = self.prepare_model("last", "t10_lj_modal", potential)
        result = self.run_md(directory, "prd", 1, f"{options} 2.6 1", time_step=1e-5)
        basin = next(line for line in result.stdout.splitlines() if "Initial basin:" in line)
        self.assertAlmostEqual(float(basin.split()[4]), -5.9561, delta=0.001)
        self.assertAlmostEqual(float(basin.split()[8]), 2.4712, delta=0.001)
        directory = self.prepare_model("limit", "t10_lj_modal", potential)
        self.run_md(directory, "prd", 1, f"{options} 2.3 1", time_step=1e-5,
                    expected_error="PRD FIRE quench did not converge")

    def test_prd_initial_correlation_and_resume(self):
        directory = self.prepare("initial", free=True)
        options = self.prd_options(correlation=5, distance=1)
        self.run_md(directory, "prd", 2, options, coupling=1e20)
        state = metadata(directory, "prd")
        self.assertEqual(state["phase"], "correlation")
        self.assertEqual(state["clock"], "2")
        self.assertEqual(state["correlation_quiet_steps"], "2")
        self.assertEqual(state["correlation_winner"], "0")
        self.run_md(directory, "prd", 2, options, resume=True, coupling=1e20)
        self.assertEqual(metadata(directory, "prd")["clock"], "4")
        # The fifth serial step finishes correlation. The sixth step runs
        # all three replicas, so the total physical clock must be eight.
        self.run_md(directory, "prd", 2, options, resume=True, coupling=1e20)
        state = metadata(directory, "prd")
        self.assertEqual(state["clock"], "8")
        self.assertEqual(state["phase"], "parallel")
        self.assertEqual(state["correlation_winner"], "-1")
        self.assertEqual(state["correlation_quiet_steps"], "0")

    def test_prd_initial_exits_are_counted_without_acceleration(self):
        directory = self.prepare("initial_exits", free=True)
        self.run_md(
            directory, "prd", 2, self.prd_options(correlation=5, distance=1e-8),
            coupling=1e20,
        )
        # The two-step correlation block (interval 4) is checked once, at its end:
        # one event, counted serially (clock 2, not accelerated by the 3 replicas).
        rows = events(directory)
        self.assertEqual(len(rows), 1)
        self.assertEqual([int(row[1]) for row in rows], [2])
        self.assertTrue(all(row[4] == "1" and row[6] == "0" for row in rows))
        self.assertEqual(metadata(directory, "prd")["correlation_quiet_steps"], "0")

    def test_prd_clock_and_coincident_exit_order(self):
        # All tests exit at step 2 or later, so both complete rounds and the
        # winner's position in the final round contribute to the clock.
        # Increments are for step-resolved checks (interval 1). With interval 4
        # the two-step run is a single block of s = 2 steps that is checked only
        # at its end, so an exit adds s * (winner + 1) and no exit adds 3 * s.
        cases = [
            ("middle", [0.06, 0.1, 0.06], 1, 1, 5),
            ("last", [0.06, 0.06, 0.1], 2, 1, 6),
            ("tie", [0.1, 0.1, 0.06], 0, 2, 4),
            ("no_exit", [0.01, 0.01, 0.01], None, 0, 6),
        ]
        for interval in (1, 4):
            options = self.prd_options(interval=interval)
            initial = self.prepare(f"clock_initial_{interval}", free=True)
            self.run_md(initial, "prd", 1, options, coupling=1e20)
            self.assertEqual(events(initial), [])
            selected = cases if interval == 1 else (cases[0], cases[2], cases[3])
            for name, speeds, winner, coincident, increment in selected:
                with self.subTest(interval=interval, case=name):
                    directory = self.root / f"{name}_{interval}"
                    shutil.copytree(initial, directory)
                    self.assertEqual(events(directory), [])
                    clock_before = int(metadata(directory, "prd")["clock"])
                    reference = (directory / "prd_basin_restart.xyz").read_text().splitlines()[2:]
                    for replica, speed in enumerate(speeds):
                        path = directory / f"prd_replica_{replica}_restart.xyz"
                        header = path.read_text().splitlines()[:2]
                        # Set known velocities in A/fs.
                        # Equal and opposite velocities preserve zero COM
                        # momentum, with a known 0.15 A displacement crossing.
                        velocities = [speed, -speed, 0, 0]
                        path.write_text("\n".join(header + [
                            f"{atom} {velocity} 0 0"
                            for atom, velocity in zip(reference, velocities)
                        ]) + "\n")
                    self.run_md(directory, "prd", 2, options, resume=True, coupling=1e20)
                    if interval > 1:
                        increment = 2 * (3 if winner is None else winner + 1)
                    self.assertEqual(int(metadata(directory, "prd")["clock"]),
                                     clock_before + increment)
                    rows = events(directory)
                    if winner is None:
                        self.assertEqual(rows, [])
                    else:
                        self.assertEqual(len(rows), 1)
                        self.assertEqual(int(rows[0][6]), winner)
                        self.assertEqual(int(rows[0][5]), coincident)
                        self.assertEqual(int(rows[0][1]), clock_before + increment)

    # Batched integration (GPUMD_REPLICA_BATCH=1) must reproduce the per-slot path bit for bit.
    BATCH_OPTIONS = {
        "remd": "replicas 4 exchange 10 temp 300 400",
        "prd": "replicas 3 event 5 dephase 10 correlate 5 distance 0.15 quench 0.01 3000",
    }

    def check_batched_matches_per_slot(self, mode):
        options = self.BATCH_OPTIONS[mode]
        start = self.prepare_large(f"{mode}_start")
        self.run_md(start, mode, 20, options, batch=0)
        runs = {}
        for batch in (0, 1):
            directory = self.copy_restart(start, f"{mode}_batch{batch}", mode)
            result = self.run_md(directory, mode, 40, options, resume=True, batch=batch)
            if batch == 1:
                self.assertIn("batched integration: on", result.stdout)
                self.assertIn("Batched integration:", result.stdout)
            runs[batch] = directory
        names = self.restart_files(runs[0], mode)
        self.assertEqual(names, self.restart_files(runs[1], mode))
        names += ["remd_exchange.out", "remd_temperature_status.out", "remd_thermo.out"] \
            if mode == "remd" else ["prd_events.out"]
        self.assert_files_identical(runs[0], runs[1], names)

    def test_batched_matches_per_slot_remd(self):
        self.check_batched_matches_per_slot("remd")

    def test_batched_matches_per_slot_prd(self):
        self.check_batched_matches_per_slot("prd")

    def prepare_dimer(self, name, length, height=24, pbc_z="T"):
        directory = self.prepare(name, free=True)
        (directory / "model.xyz").write_text(
            f'4\npbc="T T {pbc_z}" Lattice="{length} 0 0 0 24 0 0 0 {height}" '
            'Properties=species:S:1:pos:R:3\n'
            'C 1 2 2\nC 2.5 3 2.5\nC 1 9 2\nC 1 2 9\n')
        model = directory / "nep.txt"
        fields = model.read_text().split("energy_reference")[0]
        model.write_text(fields + "smooth_cutoff 2\nenergy_reference 0.125\n"
                         "@ parameters 8\n1\n0\n0\n0\n1\n0\n1\n0\n@ q_scaler 3\n1\n1\n1\n")
        return directory

    def test_restart_cross_version(self):
        baseline = Path(os.environ.get("GPUMD_BASELINE", BINARY)).resolve()
        cases = (
            ("remd", "replicas 2 exchange 2 temp 300 400"),
            ("prd", "replicas 2 event 1 dephase 0 correlate 0 distance 1e-8 quench 0.001 1000"),
        )
        for mode, options in cases:
            with self.subTest(mode=mode):
                start = self.prepare_dimer(f"{mode}_start", 24)
                self.run_md(start, mode, 1, options, batch=0, binary=baseline)
                reference = self.copy_restart(start, f"{mode}_reference", mode)
                resumed = self.copy_restart(start, f"{mode}_resumed", mode)
                self.run_md(reference, mode, 1, options, resume=True, batch=0, binary=baseline)
                result = self.run_md(resumed, mode, 1, options, resume=True, batch=1)
                self.assertIn("batched integration: on", result.stdout)
                self.assert_restart_state(resumed, mode, 2)
                names = self.restart_files(reference, mode)
                self.assertEqual(names, self.restart_files(resumed, mode))
                if mode == "remd":
                    names += ["remd_exchange.out", "remd_temperature_status.out", "remd_thermo.out"]
                else:
                    basin = "prd_basin_restart.xyz"
                    names.remove(basin)
                    old = data_rows(reference / basin)
                    new = data_rows(resumed / basin)
                    self.assertEqual(old[:2], new[:2])
                    self.assertEqual(len(old), len(new))
                    for a, b in zip(old[2:], new[2:]):
                        self.assertEqual(a[0], b[0])
                        self.assertEqual(len(b), 5)
                        for x, y in zip(a[1:], b[1:]):
                            self.assertAlmostEqual(float(x), float(y), delta=1e-10)
                    previous, = events(reference)
                    event, = events(resumed)
                    self.assertEqual(previous[:8], event[:8])
                    self.assertGreater(int(event[11]), 0)
                    self.assertLess(float(event[10]), 0.001)
                    for x, y in zip(previous[8:], event[8:]):
                        self.assertAlmostEqual(float(x), float(y), delta=1e-10)
                self.assert_files_identical(reference, resumed, names)

    def test_nep_smooth_cutoff_dimer(self):
        cases = [(6, 24, "T", 0), (5, 64, "T", None), (5, 64, "F", 1),
                 (10, 24, "T", None), (24, 24, "T", 1)]
        for length, height, pbc_z, batch in cases:
            with self.subTest(length=length, pbc_z=pbc_z, batch=batch):
                directory = self.prepare_dimer(f"dimer_{length}_{pbc_z}", length, height, pbc_z)
                result = self.run_md(directory, "remd", 1, "replicas 3 exchange 10 temp 300 400",
                                     batch=batch, dump="force potential virial")
                self.assertIn("batched integration: " + ("on" if length > 10 else "off"), result.stdout)
                for replica in range(3):
                    lines = (directory / f"trajectory_replica_{replica}.xyz").read_text().splitlines()
                    rows = [list(map(float, line.split()[1:])) for line in lines[2:]]
                    self.assertEqual(len(rows), 4)
                    dr = [rows[1][d] - rows[0][d] for d in range(3)]
                    images = [dr]
                    if length == 5:
                        images.append([dr[0] - length, dr[1], dr[2]])
                    radii = [math.sqrt(sum(d * d for d in image)) / 4 for image in images]
                    activation = math.tanh(sum(1 - x**3 * (10 - 15 * x + 6 * x**2) for x in radii))
                    force = [0.0] * 3
                    virial = [0.0] * 9
                    for image, x in zip(images, radii):
                        slope = -(1 - activation**2) * 30 * x**2 * (1 - x)**2 / 4
                        for i, d in enumerate(image):
                            f = 2 * slope * d / (4 * x)
                            force[i] += f
                            for j in range(3):
                                virial[3 * j + i] -= 0.5 * image[j] * f
                    for atom, row in enumerate(rows):
                        expected = [0.0] * 3 + [0.125] + [0.0] * 9
                        if atom < 2:
                            sign = 1 if atom == 0 else -1
                            expected = [sign * f for f in force] + [0.125 + activation] + virial
                        self.assertEqual(len(row[3:]), len(expected))
                        for actual, value in zip(row[3:], expected):
                            self.assertAlmostEqual(actual, value, delta=3e-6)

    def test_batched_replica_isolation(self):
        self.check_batch_isolation(self.prepare_large("isolation"))

    def test_sw_batch_isolation(self):
        self.check_batch_isolation(self.prepare_sw("isolation"))

    def check_batch_isolation(self, start):
        options = "replicas 3 exchange 10 temp 300 400"
        self.run_md(start, "remd", 1, options, batch=0)
        reference = self.copy_restart(start, "reference", "remd")
        changed = self.copy_restart(start, "changed", "remd")
        path = changed / "remd_replica_1_restart.xyz"
        lines = path.read_text().splitlines()
        atom = lines[2].split()
        atom[1] = str(float(atom[1]) + 0.05)
        lines[2] = " ".join(atom)
        path.write_text("\n".join(lines) + "\n")
        for directory in (reference, changed):
            result = self.run_md(directory, "remd", 1, options, resume=True, batch=1,
                                 dump="force potential virial")
            self.assertIn("batched integration: on", result.stdout)
        self.assert_files_identical(reference, changed, ["trajectory_replica_0.xyz",
                                                         "trajectory_replica_2.xyz"])
        name = "trajectory_replica_1.xyz"
        before = (reference / name).read_text().splitlines()[2].split()[4:7]
        after = (changed / name).read_text().splitlines()[2].split()[4:7]
        self.assertNotEqual(before, after)

    def test_nep_periodic_batch_rebuild(self):
        start = self.prepare_dimer("crossing", 24)
        options = "replicas 3 exchange 100 temp 300 400"
        self.run_md(start, "remd", 1, options, coupling=1e20, batch=0)
        pairs = ((22.2, 4.3, 0.85), (1.0, 9.0, 0.01), (1.8, 19.7, -0.85))
        for replica, (x, y, speed) in enumerate(pairs):
            path = start / f"remd_replica_{replica}_restart.xyz"
            lines = path.read_text().splitlines()
            mass = lines[2].split()[4]
            lines[2:] = [f"C {x} 2 2 {mass} {speed} 0 0", f"C {y} 2.2 2.35 {mass} 0 0 0",
                         f"C 1 9 2 {mass} 0 0 0", f"C 1 2 9 {mass} 0 0 0"]
            path.write_text("\n".join(lines) + "\n")

        runs = []
        trajectories = [f"trajectory_replica_{i}.xyz" for i in range(len(pairs))]
        for batch in (0, 1):
            directory = self.copy_restart(start, f"crossing_{batch}", "remd")
            result = self.run_md(directory, "remd", 30, options, resume=True, coupling=1e20,
                                 batch=batch, dump="force potential virial", dump_interval=4)
            if batch:
                self.assertIn("batched integration: on", result.stdout)
            self.assert_restart_state(directory, "remd", 31)
            runs.append(directory)
        self.assert_files_identical(*runs, trajectories + self.restart_files(runs[0], "remd"))
        for replica, (x, y, speed) in enumerate(pairs):
            rows = data_rows(runs[1] / trajectories[replica])
            self.assertIn("step=4", rows[1])
            self.assertAlmostEqual(float(rows[2][1]), (x + 3 * speed) % 24, delta=1e-8)
            fx = float(rows[2][4])
            if replica == 1:
                self.assertEqual(fx, 0.0)
            else:
                self.assertLess(fx * speed, -0.01)
                self.assertAlmostEqual(fx, -float(rows[3][4]), delta=3e-6)

    def test_batch_neighbor_overflow(self):
        options = "replicas 2 exchange 20 temp 300 400"
        # Five neighbors fill the minimum capacity. Only replica 1 gains a sixth on resume.
        fixed = ("8 8 8", "5 8 8", "11 8 8", "8 5 8", "8 11 8", "8 8 5")
        for kind, limits in (("radial", "1 3"), ("angular", "3 1")):
            start = self.prepare(kind, free=True)
            model = start / "nep.txt"
            model.write_text(model.read_text().replace("cutoff 4 4 10 10", f"cutoff 4 4 {limits}"))
            (start / "model.xyz").write_text(
                '7\nLattice="24 0 0 0 24 0 0 0 24" pbc="T T T" Properties=species:S:1:pos:R:3\n'
                + "".join(f"C {pos}\n" for pos in fixed) + "C 8 8 13.5\n")
            self.run_md(start, "remd", 1, options, coupling=1e20, batch=0)
            path = start / "remd_replica_1_restart.xyz"
            lines = path.read_text().splitlines()
            mass = lines[2].split()[4]
            lines[2:] = [f"C {pos} {mass} 0 0 0" for pos in fixed]
            lines.append(f"C 8 8 13.5 {mass} 0 0 -0.65")
            path.write_text("\n".join(lines) + "\n")
            for batch in (0, 1):
                with self.subTest(kind=kind, batch=batch):
                    run = self.copy_restart(start, f"{kind}_{batch}", "remd")
                    result = self.run_md(run, "remd", 200, options, resume=True, coupling=1e20,
                                         batch=batch, expected_error=f"NEP {kind} neighbor count")
                    self.assertIn("batched integration: " + ("on" if batch else "off"), result.stdout)
                    self.assertIn("is 6, exceeding the model limit of 5", result.stdout)
                    self.assert_files_identical(start, run, self.restart_files(start, "remd"))

    def test_sw_batch_policy(self):
        options = "replicas 2 exchange 1 temp 300 400"
        for repeat in (1, 2):
            with self.subTest(repeat=repeat):
                start = self.prepare_sw(f"sw_{repeat}")
                if repeat == 2:
                    path = start / "model.xyz"
                    rows = path.read_text().splitlines()
                    length = float(rows[1].split('"')[1].split()[0])
                    rows[0] = str(2 * int(rows[0]))
                    rows[1] = rows[1].replace(str(length), str(2 * length), 1)
                    for row in rows[2:]:
                        atom = row.split()
                        atom[1] = str(float(atom[1]) + length)
                        rows.append(" ".join(atom))
                    path.write_text("\n".join(rows) + "\n")
                self.run_md(start, "remd", 1, options, batch=0)
                runs = []
                for batch in (None, 0, 1):
                    run = self.copy_restart(start, f"sw_{repeat}_{batch}", "remd")
                    result = self.run_md(run, "remd", 3, options, resume=True, batch=batch)
                    enabled = batch != 0
                    self.assertIn("batched integration: " + ("on" if enabled else "off"), result.stdout)
                    self.assert_restart_state(run, "remd", 4)
                    runs.append(run)
                for run in runs[1:]:
                    for i in range(2):
                        name = f"remd_replica_{i}_restart.xyz"
                        self.assert_restart_xyz_close(runs[0] / name, run / name, 1e-8)

    def test_batch_choice(self):
        # On when one GPU holds at least two replicas and either at most 5000 atoms per
        # replica or at most 30000 atoms in total.
        on = "on (one concatenated system per GPU)"
        cases = [
            ("on_small_replicas", 2, 16, None, on),  # 2000 atoms, 32000 in total
            ("on_total", 3, 4, None, on),  # 6750 atoms, 27000 in total
            ("off_atoms", 3, 5, None,
             "off (6750 atoms per replica > 5000 and 33750 atoms per GPU > 30000)"),
            ("off_forced", 2, 4, 0, "off (GPUMD_REPLICA_BATCH=0)"),
        ]
        for name, repeat, replicas, batch, message in cases:
            with self.subTest(name=name):
                directory = self.prepare_large(f"batch_choice_{name}", repeat=repeat)
                options = f"replicas {replicas} exchange 10 temp 300 400"
                result = self.run_md(directory, "remd", 10, options, batch=batch)
                self.assertIn("batched integration: " + message, result.stdout)
        directory = self.prepare_large("batch_keyword")
        self.run_md(directory, "remd", 10, "replicas 4 exchange 10 temp 300 400 batch 1",
                    expected_error="Unknown multi_replica option.")

    def test_remd_output_threads(self):
        start = self.prepare_large("start", repeat=3)
        options = "replicas 2 exchange 10 temp 300 400"
        self.run_md(start, "remd", 1, options)
        runs = []
        for threads in (1, 4):
            run = self.copy_restart(start, f"threads_{threads}", "remd")
            self.run_md(run, "remd", 1, options, resume=True, output_threads=threads,
                        dump="mass velocity force potential virial")
            runs.append(run)
        trajectories = [f"trajectory_replica_{i}.xyz" for i in range(2)]
        self.assert_files_identical(*runs, trajectories + self.restart_files(runs[0], "remd"))
        self.assert_restart_state(runs[0], "remd", 2)
        for i, name in enumerate(trajectories):
            frame = data_rows(runs[0] / name)
            restart = data_rows(runs[0] / f"remd_replica_{i}_restart.xyz")
            self.assertEqual(frame[0], ["6750"])
            self.assertEqual(len(frame), 6752)
            self.assertIn("step=2", frame[1])
            self.assertIn(f"replica={i}", frame[1])
            for atom, saved in zip(frame[2:], restart[2:]):
                self.assertEqual(len(atom), 21)
                self.assertEqual(atom[0], saved[0])
                for value, expected in zip(atom[1:8], saved[1:]):
                    self.assertTrue(math.isclose(float(value), float(expected), rel_tol=2e-15))

    def test_remd_resume_preserves_schedule(self):
        # A checkpoint between exchanges must retain the mapping and global schedule.
        options = self.BATCH_OPTIONS["remd"]
        start = self.prepare_large("split_start")
        self.run_md(start, "remd", 20, options)
        initial = self.assert_restart_state(start, "remd", 20)
        for batch in (0, 1):
            with self.subTest(batch=batch):
                split = self.copy_restart(start, f"split_{batch}", "remd")
                self.run_md(split, "remd", 15, options, resume=True, batch=batch)
                self.assert_restart_state(split, "remd", 35)
                first = data_rows(split / "remd_temperature_status.out")[0]
                self.assertEqual(first, ["20"] + initial["replica_to_temperature"].split())
                self.assertEqual({int(row[0]) for row in data_rows(split / "remd_exchange.out")}, {30})
                self.run_md(split, "remd", 25, options, resume=True, batch=batch)
                self.assert_restart_state(split, "remd", 60)
                self.assertEqual({int(row[0]) for row in data_rows(split / "remd_exchange.out")},
                                 {30, 40, 50, 60})

    def test_qnep_comments_and_restart_solver_validation(self):
        for mode in ("remd", "prd"):
            options = ("replicas 2 exchange 2 temp 300 400" if mode == "remd" else
                       "replicas 2 event 2 dephase 0 correlate 5 distance 0.5 quench 0.001 2000")
            # Solver/mode cross-product is unnecessary: both solvers are
            # also exercised against ordinary GPUMD.
            for solver in (("pppm",) if mode == "remd" else ("ewald",)):
                with self.subTest(mode=mode, solver=solver):
                    directory = self.prepare(f"{mode}_{solver}", charge=True)
                    self.run_md(directory, mode, 1, options,
                                kspace=f"{solver} # electrostatics")
                    self.assertEqual(metadata(directory, mode)["kspace"], solver)
                    self.run_md(directory, mode, 1, options, kspace=solver, resume=True)
                    before = (directory / f"{mode}_restart.meta").read_bytes()
                    other = "ewald" if solver == "pppm" else "pppm"
                    self.run_md(directory, mode, 1, options, kspace=other, resume=True,
                                expected_error=f"{mode.upper()} restart kspace does not match")
                    self.assertEqual((directory / f"{mode}_restart.meta").read_bytes(), before)
                    if solver == "pppm":
                        # Omitting kspace must resolve to the same default.
                        self.run_md(directory, mode, 1, options, resume=True)

    def assert_restart_xyz_close(self, first, second, tolerance):
        a, b = first.read_text().splitlines(), second.read_text().splitlines()
        self.assertEqual(a[0], b[0])
        self.assertEqual(len(a), len(b))
        # The comment line also stores the potential energy, which is compared numerically.
        comments = []
        for line in (a[1], b[1]):
            fields = line.split()
            energy = [f for f in fields if f.startswith("potential_energy=")]
            self.assertEqual(len(energy), 1)
            comments.append(([f for f in fields if f not in energy],
                             float(energy[0].split("=", 1)[1])))
        self.assertEqual(comments[0][0], comments[1][0])
        self.assertAlmostEqual(comments[0][1], comments[1][1],
                               delta=1e-9 * abs(comments[0][1]))
        largest = 0.0
        for row_a, row_b in zip(a[2:], b[2:]):
            tokens_a, tokens_b = row_a.split(), row_b.split()
            self.assertEqual(tokens_a[0], tokens_b[0])
            for x, y in zip(tokens_a[1:], tokens_b[1:]):
                largest = max(largest, abs(float(x) - float(y)))
        self.assertLess(largest, tolerance, f"{first.name}: largest difference {largest}")

    def test_qnep_large_box_concurrent_resume(self):
        # Two qNEP replicas on one GPU use the large-box path concurrently, each on its own
        # stream. Compare repeated runs from the same checkpoint to catch stream races.
        # PPPM charge spreading uses floating-point atomics, so allow roundoff there.
        # Split continuation checks the saved state, without requiring the same trajectory.
        options = "replicas 2 exchange 5 temp 300 400"
        for solver in ("ewald", "pppm"):
            with self.subTest(solver=solver):
                start = self.prepare_large(f"qnep_large_{solver}", charge=True)
                self.run_md(start, "remd", 5, options, kspace=solver)
                runs = []
                for name in ("whole", "again"):
                    whole = self.copy_restart(start, f"qnep_large_{solver}_{name}", "remd")
                    self.run_md(whole, "remd", 10, options, kspace=solver, resume=True)
                    self.assert_restart_state(whole, "remd", 15)
                    runs.append(whole)
                split = self.copy_restart(start, f"qnep_large_{solver}_split", "remd")
                self.run_md(split, "remd", 4, options, kspace=solver, resume=True)
                self.assert_restart_state(split, "remd", 9)
                self.run_md(split, "remd", 6, options, kspace=solver, resume=True)
                self.assert_restart_state(split, "remd", 15)
                names = self.restart_files(runs[0], "remd")
                if solver == "ewald":
                    self.assert_files_identical(runs[0], runs[1], names + ["remd_exchange.out"])
                else:
                    for name in names:
                        if name.endswith(".xyz"):
                            self.assert_restart_xyz_close(
                                runs[0] / name, runs[1] / name, tolerance=1e-6)
                    accepted = [[row[-1] for row in data_rows(run / "remd_exchange.out")]
                                for run in runs]
                    self.assertEqual(accepted[0], accepted[1])

    def test_qnep_matches_plain_gpumd(self):
        for solver in ("ewald", "pppm"):
            for size in ("small", "large"):
                with self.subTest(solver=solver, size=size):
                    name = f"qnep_plain_{solver}_{size}"
                    if size == "large":
                        directory = self.prepare_large(name, charge=True)
                    else:
                        directory = self.prepare(name, charge=True)
                    plain = self.root / f"{name}_plain"
                    shutil.copytree(directory, plain)

                    self.run_md(directory, "remd", 1, "replicas 2 exchange 1 temp 300 400",
                                kspace=solver)
                    row = data_rows(directory / "remd_thermo.out")[0]
                    replica_energies = [float(row[2]), float(row[5])]

                    # A zero time step keeps the positions: the energy is the initial one.
                    (plain / "run.in").write_text(
                        f"potential nep.txt\nkspace {solver}\nvelocity 300\nensemble nve\n"
                        "time_step 0\ndump_thermo 1\nrun 1\n")
                    result = subprocess.run(
                        [str(BINARY)], cwd=plain, text=True, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=120, env=ENV,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    plain_energy = float(data_rows(plain / "thermo.out")[0][2])
                    for energy in replica_energies:
                        self.assertAlmostEqual(
                            energy, plain_energy, delta=1e-6 * abs(plain_energy))

    def test_qnep_force_energy_virial(self):
        source = ROOT / "tests/regression/gpumd/fixtures/potentials/t10_qnep3.txt"
        model = source.read_text()
        self.assertIn("model qnep3\n", model)
        for mode, length, solver in (("qnep1", 10, "ewald"), ("qnep2", 10, "pppm 0.6"),
                                     ("qnep3", 18, "pppm 0.6")):
            with self.subTest(mode=mode, length=length, solver=solver):
                directory = self.root / mode
                directory.mkdir()
                (directory / "nep.txt").write_text(model.replace("model qnep3", f"model {mode}", 1))
                header = (f'6\npbc="T T T" Lattice="{length} 0 0 0 {length} 0 0 0 {length}" '
                          'Properties=species:S:1:pos:R:3\n')
                (directory / "model.xyz").write_text(
                    header + "H 0.9 1.3 2.0\nO 2.5 1.1 3.1\nH 8.0 1.7 2.7\n"
                    "O 4.1 4.2 2.8\nH 3.3 4.5 4.2\nO 7.4 2.4 1.9\n")
                self.run_md(directory, "remd", 1, "replicas 2 exchange 10 temp 300 400",
                            kspace=solver, dump="force potential virial")
                tolerance = 5e-6 if solver == "ewald" else 3e-5
                self.check_force_energy_virial(directory, tolerance)

    def check_force_energy_virial(self, directory, tolerance, batched=(), auxiliary=()):
        commands = [line for line in (directory / "run.in").read_text().splitlines()
                    if line.startswith(("potential ", "kspace ", "dftd3 "))]
        files = commands[0].split()[1:]
        properties = "species:S:1:pos:R:3:forces:R:3:energy_atom:R:1:virial:R:9"
        model = (directory / "model.xyz").read_text().splitlines()
        for replica in range(2):
            name = f"trajectory_replica_{replica}.xyz"
            frame = data_rows(directory / name)
            self.assertEqual(len(frame), int(model[0]) + 2)
            self.assertIn(f"Properties={properties}", frame[1])
            plain = directory / f"plain_{replica}"
            plain.mkdir()
            for filename in [*files, *auxiliary]:
                shutil.copyfile(directory / filename, plain / filename)
            rows = [" ".join(row[:4] + original.split()[4:])
                    for row, original in zip(frame[2:], model[2:])]
            (plain / "model.xyz").write_text("\n".join(model[:2] + rows) + "\n")
            (plain / "run.in").write_text(
                "\n".join(commands) + "\nvelocity 300\nensemble nve\n"
                "time_step 0\ndump_xyz 1 ref.xyz precision double force potential virial\n"
                "run 1\n")
            run = subprocess.run(
                [str(BINARY)], cwd=plain, env=ENV, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            (plain / "run.log").write_text(run.stdout)
            self.assertEqual(run.returncode, 0, run.stdout)
            reference = data_rows(plain / "ref.xyz")
            frames = [frame] + [data_rows(run / name) for run in batched]
            for actual in frames:
                self.assertEqual(len(actual), len(reference))
                self.assertIn(f"Properties={properties}", actual[1])
                self.assertIn(f"Properties={properties}", reference[1])
                for atom, (a, b) in enumerate(zip(actual[2:], reference[2:])):
                    self.assertEqual(a[0], b[0])
                    self.assertEqual(len(a), 17)
                    self.assertEqual(len(b), 17)
                    for column, (x, y) in enumerate(zip(a[1:], b[1:]), 1):
                        tol = 1e-12 if column < 4 else tolerance
                        self.assertTrue(
                            math.isfinite(float(x)) and
                            math.isclose(float(x), float(y), abs_tol=tol, rel_tol=tol),
                            f"{replica=} {atom=} {column=}: {x} vs {y}")
            for start, end in ((4, 7), (7, 8), (8, 17)):
                self.assertGreater(
                    sum(abs(float(x)) for row in reference[2:] for x in row[start:end]), 1e-5)

    def prepare_model(self, name, system, potential):
        directory = self.root / name
        directory.mkdir()
        shutil.copyfile(REGRESSION / f"systems/{system}.xyz", directory / "model.xyz")
        shutil.copyfile(potential, directory / "nep.txt")
        return directory

    def prepare_sw(self, name):
        return self.prepare_model(name, "t10_diamond_si", ROOT / "potentials/sw/Si_Stillinger_1985.txt")

    def test_local_force_energy_virial(self):
        options = "replicas 2 exchange 2 temp 300 400"
        cases = [
            ("nep", "t10_diamond_si", ROOT / "potentials/nep/Si_2022_NEP4_3body.txt"),
            ("sw", "t10_diamond_si", ROOT / "potentials/sw/Si_Stillinger_1985.txt"),
            ("tersoff_1988", "t10_tersoff_1988_c", REGRESSION / "potentials/t10_tersoff1988.txt"),
            ("tersoff_1989", "t10_diamond_si", ROOT / "potentials/tersoff/Si_Tersoff_1989.txt"),
            ("eam_zhou", "t10_eam_dai_cu", ROOT / "potentials/eam/Cu_Zhou_2004.txt"),
            ("eam_dai", "t10_eam_dai_cu", ROOT / "potentials/eam/Cu_Dai_2006.txt"),
            ("alloy", "t10_eam_alloy_cuni", ROOT / "potentials/eam/CuNi.eam.alloy"),
            ("adp", "t10_adp_ta", ROOT / "potentials/adp/Ta.adp.txt"),
            ("lj", "t10_lj_modal", REGRESSION / "potentials/neighbor_alias_lj.txt"),
        ]
        for name, system, potential in cases:
            with self.subTest(model=name):
                start = self.prepare_model(name, system, potential)
                self.run_md(start, "remd", 1, options, batch=0)
                runs = []
                for batch in (0, None, 1):
                    run = self.copy_restart(start, f"{name}_{batch}", "remd")
                    result = self.run_md(run, "remd", 1, options, resume=True, batch=batch,
                                         dump="force potential virial")
                    enabled = batch != 0
                    self.assertIn("batched integration: " + ("on" if enabled else "off"), result.stdout)
                    if enabled:
                        self.assertIn("Batched integration:", result.stdout)
                    self.assert_restart_state(run, "remd", 2)
                    runs.append(run)
                self.check_force_energy_virial(runs[0], 5e-6, batched=runs[1:])

    def test_nep_neighbor_limits(self):
        for charge in (False, True):
            for length in (12, 24):
                for kind, limits in (("radial", "2 3"), ("angular", "3 2")):
                    with self.subTest(charge=charge, length=length, kind=kind):
                        directory = self.root / f"{charge}_{length}_{kind}"
                        directory.mkdir()
                        example = "qnep_train" if charge else "nep_train"
                        model = (ROOT / f"examples/{example}/nep.txt").read_text()
                        self.assertIn("cutoff 8 4 73 8", model)
                        (directory / "nep.txt").write_text(
                            model.replace("cutoff 8 4 73 8", f"cutoff 8 4 {limits}", 1))
                        # All seven other corners lie within both cutoffs, even in the small box.
                        (directory / "model.xyz").write_text(
                            f'8\nLattice="{length} 0 0 0 {length} 0 0 0 {length}" '
                            'pbc="T T T" Properties=species:S:1:pos:R:3\n'
                            'Te 2 2 2\nPb 4 2 2\nPb 2 4 2\nTe 4 4 2\n'
                            'Pb 2 2 4\nTe 4 2 4\nTe 2 4 4\nPb 4 4 4\n')
                        message = f"NEP {kind} neighbor count"
                        (directory / "run.in").write_text(
                            "potential nep.txt\nvelocity 300\ntime_step 0.5\nensemble nve\nrun 1\n")
                        run = subprocess.run([str(BINARY)], cwd=directory, env=ENV, text=True,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
                        self.assertEqual(run.returncode, 1, run.stdout)
                        self.assertIn(message, run.stdout)
                        self.assertIn("is 7, exceeding the model limit of 6", run.stdout)
                        result = self.run_md(directory, "remd", 1, "replicas 2 exchange 10 temp 300 400",
                                             expected_error=message)
                        self.assertIn("is 7, exceeding the model limit of 6", result.stdout)

    def test_sw_prd_resume(self):
        directory = self.prepare_sw("sw")
        options = self.prd_options(interval=2, distance=1.0)
        self.run_md(directory, "prd", 2, options, batch=0)
        result = self.run_md(directory, "prd", 2, options, resume=True, batch=1)
        self.assertIn("Batched integration:", result.stdout)
        self.assert_restart_state(directory, "prd", 4)

    def test_reject_multiple_potentials(self):
        directory = self.prepare_sw("two")
        self.run_md(directory, "remd", 1, "replicas 2 exchange 10 temp 300 400",
                    extra="potential nep.txt", expected_error="one potential command")

    def test_dftd3_restart(self):
        directory = self.prepare_model(
            "d3", "t10_diamond_si", ROOT / "potentials/nep/Si_2022_NEP4_3body.txt")
        options = "replicas 2 exchange 10 temp 300 400"
        result = self.run_md(directory, "remd", 1, options, extra="dftd3 pbe 6.4 3.7 bj",
                             batch=1, dump="force potential virial")
        self.assertIn("batched integration: off", result.stdout)
        self.check_force_energy_virial(directory, 5e-6)
        self.run_md(directory, "remd", 1, options, extra="dftd3 pbe 6.1 3.7 bj", resume=True,
                    expected_error="potential file does not match")

    def test_vdw_force_energy_virial(self):
        for model, solver in (("t10_nep_vdw", "ewald"), ("t10_qnep3_vdw", "pppm")):
            with self.subTest(model=model):
                directory = self.prepare_model(
                    model, "t10_long_range_ttt", REGRESSION / f"potentials/{model}.txt")
                self.run_md(directory, "remd", 1, "replicas 2 exchange 10 temp 300 400",
                            kspace=solver, dump="force potential virial")
                self.check_force_energy_virial(directory, 3e-5)

    def test_molecular_topology_restart(self):
        directory = self.root / "chain"
        directory.mkdir()
        for name in ("chain.ff", "chain.top", "chain.xyz"):
            shutil.copyfile(REGRESSION / "molecular" / name, directory / name)
        (directory / "chain.xyz").rename(directory / "model.xyz")
        potential = "chain.ff chain.top"
        options = "replicas 2 exchange 10 temp 300 400"
        self.run_md(directory, "remd", 1, options, potential=potential, dump="force potential virial")
        self.check_force_energy_virial(directory, 5e-6)
        self.run_md(directory, "remd", 1, options, potential=potential, resume=True)
        self.assert_restart_state(directory, "remd", 2)
        topology = directory / "chain.top"
        topology.write_text(topology.read_text().replace("0.5 0.5", "0.4 0.5"))
        self.run_md(directory, "remd", 1, options, potential=potential, resume=True,
                    expected_error="potential file does not match")

    def test_meam_parameter_restart(self):
        source = ROOT / "potentials/meam/Ge"
        directory = self.prepare_model("meam", "t10_meam_ge", source / "meam.txt")
        files = ("library.meam", "Ge.meam")
        for filename in files:
            shutil.copyfile(source / filename, directory / filename)
        options = "replicas 2 exchange 10 temp 300 400"
        self.run_md(directory, "remd", 1, options, dump="force potential virial")
        self.check_force_energy_virial(directory, 1e-5, auxiliary=files)
        self.run_md(directory, "remd", 1, options, resume=True)
        for filename in files:
            with self.subTest(filename=filename):
                path = directory / filename
                path.write_text(path.read_text().replace("1.880", "1.890", 1)
                                if filename == "Ge.meam" else path.read_text() + "\n")
                self.run_md(directory, "remd", 1, options, resume=True,
                            expected_error="potential file does not match")
                shutil.copyfile(source / filename, path)

    def test_ilp_groups(self):
        directory = self.root / "ilp"
        directory.mkdir()
        source = ROOT / "potentials/hybrid_sw_ilp"
        shutil.copyfile(source / "sw_ilp_mos2_ILP_oywg_2018.txt", directory / "ilp.txt")
        shutil.copyfile(source / "sw_ilp_mos2_SW_jjw_2018.txt", directory / "sw.txt")
        (directory / "model.xyz").write_text(
            '4\nLattice="40 0 0 0 40 0 0 0 40" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:group:I:2\n'
            'Mo 5 5 10 0 0\nS 7.5 5 10 0 1\nMo 5 24 10 0 0\nS 5 24 15 1 2\n')
        potential = "ilp.txt sw.txt"
        self.run_md(directory, "remd", 1, "replicas 2 exchange 10 temp 300 400",
                    potential=potential, dump="force potential virial")
        self.check_force_energy_virial(directory, 5e-6)

    def test_fcp_unwrapped_positions(self):
        directory = self.root / "fcp"
        directory.mkdir()
        (directory / "model.xyz").write_text(
            '3\nLattice="20 0 0 0 16 0 0 0 16" pbc="T T T" Properties=species:S:1:pos:R:3\n'
            'Si 1.3 6.04 5.94\nSi -0.29 6.06 5.98\nSi 18.47 5.96 6.07\n')
        (directory / "fcp.txt").write_text("fcp 1 Si\n2 2\n.\n")
        (directory / "r0.in").write_text("1.375 6 6\n-0.125 6 6\n18.375 6 6\n")
        (directory / "clusters_order2.in").write_text(
            "5\n0 2 0\n2 0 0\n1 0 0\n0 1 0\n1 1 0\n")
        (directory / "fcs_order2.in").write_text("1\n" + "".join(
            f"{a} {b} {4 + a if a == b else 0}\n" for a in range(3) for b in range(3)))
        options = "replicas 2 exchange 10 temp 300 400"
        self.run_md(directory, "remd", 1, options, potential="fcp.txt", dump="force potential virial")
        for replica in range(2):
            rows = data_rows(directory / f"trajectory_replica_{replica}.xyz")
            self.assertLess(float(rows[3][1]), 0)
        files = ("r0.in", "clusters_order2.in", "fcs_order2.in")
        self.check_force_energy_virial(directory, 5e-6, auxiliary=files)
        (directory / "r0.in").write_text("1.38 6 6\n-0.125 6 6\n18.375 6 6\n")
        self.run_md(directory, "remd", 1, options, potential="fcp.txt", resume=True,
                    expected_error="potential file does not match")

    def test_reaxff_charge(self):
        directory = self.root / "reaxff"
        directory.mkdir()
        (directory / "model.xyz").write_text(
            '7\nLattice="30 0 0 0 16 0 0 0 16" pbc="T T T" '
            'Properties=species:S:1:pos:R:3:charge:R:1\n'
            'O 10 6 6 -0.25\nO 11.48 6 6 -0.25\nH 9.12 6.84 6 0.25\n'
            'H 12.86 6.15 6.66 0.25\nO 7.45 7.8 6.1 -0.5\n'
            'H 6.8 7.2 6.7 0.25\nH 7.4 8.86 6.2 0.25\n')
        (directory / "potential.txt").write_text(
            "reaxff 2 O H\nffield ffield.reax\nprecision double\nqeq 1\nqeq_tol 1e-10\n"
            "tabulate 0\nbond_cut 2\nnonb_cut 5\nhbond_cut 4\n")
        values = [2, 3, 1, 2, 3, 0, 1, 1, 1, 1, 0, 0, 5, 0, 2, 3, 2, 1, 0, 2,
                  1, 1, 0, 3, 2, 1, 0, 2, 6, .1, 2, 1, 1, .2, 0, 1, 0, 0, 2]
        lines = ["Synthetic peroxide", str(len(values)), *map(str, values), "2", "", "", "",
                 "O .9 2 16 1.5 .08 1 .8 6", "5 2 2 2 0 8 16 2", "0 1 0 1 2 1 0 0", "-1 2 0 2 1 0 0 0",
                 "H .7 1 1 1.2 .04 1 0 1", "5 2 1 2 0 4 14 1", "0 1 0 1 2 1 0 0", "-1 2 0 1 1 0 0 0",
                 "3", ""]
        for pair in ("1 1", "1 2", "2 2"):
            lines.extend([f"{pair} 40 5 0 -.3 0 1 0 .1", "2 -.2 4 0 -.018 6 1 0"])
        lines.extend(["0", "2", "2 1 1 70 12 1 .2 1 .1 2", "2 1 2 68 8 1 .2 1 .1 2",
                      "1", "2 1 1 2 3 2 1 -.3 1", "1", "1 2 1 1.9 -4 3 2"])
        field = directory / "ffield.reax"
        field.write_text("\n".join(lines) + "\n")
        options = "replicas 2 exchange 2 temp 300 400"
        self.run_md(directory, "remd", 5, options, time_step=0.1, potential="potential.txt",
                    dump="force potential virial", dump_interval=5)
        self.check_force_energy_virial(directory, 5e-6, auxiliary=(field.name,))
        self.run_md(directory, "remd", 1, options, time_step=0.1, potential="potential.txt", resume=True)
        self.assert_restart_state(directory, "remd", 6)
        field.write_text(field.read_text().replace("1.9 -4", "1.9 -3"))
        self.run_md(directory, "remd", 1, options, time_step=0.1, potential="potential.txt", resume=True,
                    expected_error="potential file does not match")

    def test_species_subset_matches_plain_gpumd(self):
        # For a model.xyz with only some species of a multi-element NEP, gpumd evaluates a
        # compact copy of the model with renumbered types. A replica run must use the same
        # model: its initial potential energy equals that of an ordinary gpumd run.
        directory = self.prepare("subset")
        lines = (directory / "model.xyz").read_text().splitlines()
        number = int(lines[0])
        lattice = lines[1].split('Lattice="')[1].split('"')[0]
        rows = [row.split() for row in lines[2:2 + number] if row.split()[0] == "Pb"]
        with open(directory / "model.xyz", "w") as output:
            output.write(f"{len(rows)}\n")
            output.write(f'pbc="T T T" Lattice="{lattice}" Properties=species:S:1:pos:R:3:vel:R:3\n')
            for tokens in rows:
                output.write(" ".join(tokens[:4]) + " 0 0 0\n")
        plain = self.root / "subset_plain"
        shutil.copytree(directory, plain)

        result = self.run_md(directory, "remd", 1, "replicas 2 exchange 1 temp 300 400")
        self.assertIn("type 0 = Pb", result.stdout)
        replica_energy = float(data_rows(directory / "remd_thermo.out")[0][2])

        # Zero velocities and a tiny time step: the energy after one step is the initial one.
        (plain / "run.in").write_text(
            "potential nep.txt\ntime_step 0.0001\nensemble nve\ndump_thermo 1\nrun 1\n")
        result = subprocess.run(
            [str(BINARY)], cwd=plain, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120, env=ENV,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        plain_energy = float(data_rows(plain / "thermo.out")[0][2])
        self.assertAlmostEqual(replica_energy, plain_energy, delta=1e-6 * abs(plain_energy))

    def test_pppm_spacing_restart_validation(self):
        for mode in ("remd", "prd"):
            options = ("replicas 2 exchange 2 temp 300 400" if mode == "remd" else
                       "replicas 2 event 2 dephase 0 correlate 5 distance 0.5 quench 0.001 2000")
            with self.subTest(mode=mode):
                directory = self.prepare(f"{mode}_spacing", charge=True)
                self.run_md(directory, mode, 1, options, kspace="pppm 0.5")
                self.assertEqual(metadata(directory, mode)["kspace"], "pppm 0.5")
                self.run_md(directory, mode, 1, options, kspace="pppm 0.5", resume=True)
                before = (directory / f"{mode}_restart.meta").read_bytes()
                for kspace in (("pppm 1.0",) if mode == "remd" else ("pppm",)):
                    self.run_md(directory, mode, 1, options, kspace=kspace, resume=True,
                                expected_error=f"{mode.upper()} restart kspace does not match")
                self.assertEqual((directory / f"{mode}_restart.meta").read_bytes(), before)

    def test_restart_velocity_layouts(self):
        for mode in ("remd", "prd"):
            start = self.prepare(f"{mode}_velocity_start", free=True)
            options = ("replicas 2 exchange 10 temp 300 400" if mode == "remd" else
                       "replicas 2 event 2 dephase 0 correlate 0 distance 1")
            self.run_md(start, mode, 1, options, coupling=1e20)
            self.assert_restart_state(start, mode, 1)
            for natural in ((False,) if mode == "remd" else (True,)):
                with self.subTest(mode=mode, natural_velocity=natural):
                    directory = self.copy_restart(start, f"{mode}_velocity_{natural}", mode)
                    positions = []
                    for replica in range(2):
                        path = directory / f"{mode}_replica_{replica}_restart.xyz"
                        lines = path.read_text().splitlines()
                        positions.append([float(row.split()[1]) for row in lines[2:]])
                        if natural:
                            lines[1] = lines[1].replace("vel:R:3", "vel:R:3:vel_natural:R:3")
                        for atom, speed in enumerate((0.01, -0.01, 0, 0)):
                            fields = lines[atom + 2].split()[:5]
                            if natural:
                                # The displayed vel is deliberately zero: older files must
                                # use vel_natural. 0.1018051 internal units = 0.01 A/fs.
                                fields += ["0", "0", "0", repr(speed * 10.18051), "0", "0"]
                            else:
                                fields += [repr(speed), "0", "0"]
                            lines[atom + 2] = " ".join(fields)
                        path.write_text("\n".join(lines) + "\n")
                    self.run_md(directory, mode, 1, options, resume=True, coupling=1e20)
                    self.assert_restart_state(directory, mode, 2)
                    for replica in range(2):
                        rows = (directory / f"{mode}_replica_{replica}_restart.xyz").read_text().splitlines()[2:]
                        for atom, speed in enumerate((0.01, -0.01, 0, 0)):
                            self.assertAlmostEqual(float(rows[atom].split()[1]),
                                                   positions[replica][atom] + speed, delta=1e-12)

    def test_incompatible_restart_version_is_rejected(self):
        for mode in ("remd", "prd"):
            with self.subTest(mode=mode):
                directory = self.prepare(mode, free=True)
                options = ("replicas 2 exchange 2 temp 300 400" if mode == "remd" else
                           self.prd_options())
                self.run_md(directory, mode, 1, options)
                path = directory / f"{mode}_restart.meta"
                version = metadata(directory, mode)["format_version"]
                path.write_text(path.read_text().replace(
                    f"format_version {version}", f"format_version {int(version) - 1}"
                ))
                self.run_md(directory, mode, 1, options, resume=True,
                            expected_error=f"Unsupported {mode.upper()} restart format_version")

    def test_two_replica_exchange_rounds(self):
        directory = self.prepare("two_replica_rounds", free=True)
        options = "replicas 2 exchange 2 temp 300 400"
        self.run_md(directory, "remd", 6, options)
        self.run_md(directory, "remd", 4, options, resume=True)
        rows = data_rows(directory / "remd_exchange.out")
        self.assertEqual([int(row[0]) for row in rows], [2, 4, 6, 8, 10])

    def test_verbose_options_are_rejected(self):
        for mode in ("remd", "prd"):
            options = ("replicas 2 exchange 2 temp 300 400" if mode == "remd" else
                       self.prd_options())
            error = ("Unknown multi_replica option." if mode == "remd" else
                     "Unknown multi_replica prd option.")
            for option in (("verbose",) if mode == "remd" else ("verbose_output",)):
                with self.subTest(mode=mode, option=option):
                    directory = self.prepare(f"{mode}_{option}", free=True)
                    self.run_md(directory, mode, 1, f"{options} {option}",
                                expected_error=error)

    def test_dephase_input_validation(self):
        cases = [
            ("dephase 2 5", "accepts exactly one step count"),
            ("dephase -1", "one non-negative step count"),
            ("dephase", "one non-negative step count"),
            ("", "PRD requires replicas, event, dephase, correlate, and distance"),
        ]
        for i, (dephase, error) in enumerate(cases):
            with self.subTest(dephase=dephase):
                directory = self.prepare(f"invalid_dephase_{i}", free=True)
                options = f"replicas 3 event 1 {dephase} correlate 0 distance 1"
                self.run_md(directory, "prd", 1, options, expected_error=error)

    def test_dephase_retry_limit(self):
        directory = self.prepare("dephase_retry_limit", free=True)
        self.run_md(directory, "prd", 1,
                    "replicas 3 event 1 dephase 5 correlate 0 distance 1e-12 max_dephase_retries 2",
                    expected_error="PRD dephasing exceeded max_dephase_retries")

    def test_multi_replica_exchange_schedule(self):
        pairs = {
            4: [[(0, 1), (2, 3)], [(1, 2)]],
        }
        for replicas, rounds in pairs.items():
            with self.subTest(replicas=replicas):
                directory = self.prepare(f"remd_{replicas}", free=True)
                options = f"replicas {replicas} exchange 2 temp 300 400"
                self.run_md(directory, "remd", 4, options)
                self.run_md(directory, "remd", 4, options, resume=True)
                rows = data_rows(directory / "remd_exchange.out")
                expected = [(step, low, high)
                            for step, matching in zip((2, 4, 6, 8), rounds * 2)
                            for low, high in matching]
                self.assertEqual(
                    [(int(row[0]), int(row[3]), int(row[4])) for row in rows], expected
                )
                # Equal potential energies imply unit acceptance probability.
                label_to_replica = list(range(replicas))
                for row in rows:
                    low, high = int(row[3]), int(row[4])
                    self.assertEqual([int(row[1]), int(row[2])],
                                     [label_to_replica[low], label_to_replica[high]])
                    self.assertEqual(float(row[9]), 0.0)
                    self.assertEqual(float(row[10]), 1.0)
                    self.assertEqual(int(row[11]), 1)
                    label_to_replica[low], label_to_replica[high] = (
                        label_to_replica[high], label_to_replica[low]
                    )
                state = metadata(directory, "remd")
                self.assertEqual(list(map(int, state["temperature_to_replica"].split())),
                                 label_to_replica)
                self.assertEqual(list(map(int, state["replica_to_temperature"].split())),
                                 [label_to_replica.index(r) for r in range(replicas)])

    def test_restart_parameter_mismatch_is_rejected(self):
        cases = [
            ("remd", "replicas 2 exchange 2 temp 300 400", "exchange 2", "exchange 3",
             "REMD restart exchange_interval does not match"),
            ("prd", "replicas 3 event 2 dephase 5 correlate 0 distance 1",
             "dephase 5", "dephase 6", "PRD restart dephase_steps does not match"),
        ]
        for mode, options, old, new, error in cases:
            with self.subTest(mode=mode):
                directory = self.prepare(f"mismatch_{mode}", free=True)
                self.run_md(directory, mode, 2, options)
                restart = directory / f"{mode}_restart.meta"
                before = restart.read_bytes()
                self.run_md(directory, mode, 1, options.replace(old, new),
                            resume=True, expected_error=error)
                self.assertEqual(restart.read_bytes(), before)


if __name__ == "__main__":
    print(f"Replica executable: {BINARY}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES={ENV['CUDA_VISIBLE_DEVICES']}", flush=True)
    unittest.main(verbosity=2)
