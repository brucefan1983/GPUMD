import shutil
import io
import json
from contextlib import redirect_stdout
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import run_regression as runner


class ManifestLayoutTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for relative in ("manifest.json", "gpumd/manifest.json", "nep/manifest.json"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(runner.PACKAGE_ROOT / relative, target)
        self.patch = patch.multiple(
            runner, PACKAGE_ROOT=self.root, MANIFEST_PATH=self.root / "manifest.json"
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_missing_program_manifest_is_an_error(self):
        (self.root / "nep/manifest.json").unlink()
        with self.assertRaisesRegex(runner.ConfigurationError, "Cannot read.*nep"):
            runner.read_manifest_data()

    def test_duplicate_json_key_is_rejected_in_each_manifest(self):
        for relative in ("manifest.json", "gpumd/manifest.json", "nep/manifest.json"):
            with self.subTest(path=relative):
                path = self.root / relative
                original = path.read_text()
                path.write_text('{"fixtures": {}, "fixtures": {}}')
                try:
                    with self.assertRaisesRegex(runner.ConfigurationError, "Duplicate JSON key"):
                        runner.read_manifest_data()
                finally:
                    path.write_text(original)

    def test_duplicate_fixture_cannot_overwrite_another_program(self):
        gpumd = json.loads((self.root / "gpumd/manifest.json").read_text())
        path = self.root / "nep/manifest.json"
        nep = json.loads(path.read_text())
        name = next(iter(gpumd["fixtures"]))
        nep["fixtures"][name] = gpumd["fixtures"][name]
        path.write_text(json.dumps(nep))
        with self.assertRaisesRegex(runner.ConfigurationError, "Duplicate fixture name"):
            runner.read_manifest_data()

    def test_case_cannot_move_to_the_wrong_program(self):
        path = self.root / "nep/manifest.json"
        nep = json.loads(path.read_text())
        nep["cases"][0]["program"] = "gpumd"
        path.write_text(json.dumps(nep))
        with self.assertRaisesRegex(runner.ConfigurationError, "only nep cases"):
            runner.read_manifest_data()


class RunnerImportTests(unittest.TestCase):
    def test_shared_runner_import_needs_only_standard_library(self):
        result = subprocess.run(
            [sys.executable, "-S", "-c",
             "import runpy, sys; runpy.run_path(sys.argv[1]); "
             "assert 'numpy' not in sys.modules",
             str(Path(runner.__file__).resolve())],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class DifferentialRunnerTests(unittest.TestCase):
    def setUp(self):
        runner.WORK_ROOT.mkdir(parents=True, exist_ok=True)
        self.invocation_root = Path(
            tempfile.mkdtemp(prefix="runner-test-", dir=runner.WORK_ROOT)
        )
        self.addCleanup(shutil.rmtree, self.invocation_root, True)
        self.recorder = runner.DifferenceRecorder(self.invocation_root)

    def make_case(self, case_id, outputs, status="PASS"):
        runs = {}
        for role in ("baseline", "candidate"):
            workdir = self.invocation_root / "cases" / case_id / role
            workdir.mkdir(parents=True)
            for output, data in outputs.items():
                output_path = workdir / output
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(data)
            runs[role] = {"workdir": str(workdir)}
        return {
            "id": case_id,
            "status": status,
            "runs": runs,
            "workdirs_retained": True,
        }

    def package_source(self, path):
        return "package:" + path.relative_to(runner.PACKAGE_ROOT).as_posix()

    def minimal_run_case(self, case_id, executable_text, mutable_inputs=None):
        source_dir = self.invocation_root / "sources" / case_id
        source_dir.mkdir(parents=True)
        model = source_dir / "model.xyz"
        model.write_text("1\nminimal\nCu 0 0 0\n", encoding="utf-8")
        potential = source_dir / "potential.txt"
        potential.write_text("unused by fake executable\n", encoding="utf-8")
        run_input = source_dir / "run.in"
        run_input.write_text("potential potential.txt\n", encoding="utf-8")
        executable = source_dir / "fake_gpumd.py"
        executable.write_text(executable_text, encoding="utf-8")
        executable.chmod(0o755)
        case = {
            "id": case_id,
            "fixture": "minimal",
            "input": self.package_source(run_input),
            "outputs": [],
            "expect": "success",
        }
        if mutable_inputs is not None:
            case["mutable_inputs"] = mutable_inputs
        manifest = {
            "defaults": {"timeout_s": 1.0},
            "fixtures": {
                "minimal": {
                    "stage": [
                        {"source": self.package_source(model), "target": "model.xyz"},
                        {
                            "source": self.package_source(potential),
                            "target": "potential.txt",
                        },
                    ]
                }
            },
        }
        return executable, case, manifest

    def test_exact_comparison_preserves_order(self):
        expected = b"alpha\nbeta\n"
        runner.compare_exact_bytes(expected, b"alpha\n" + b"beta\n", "ordered", self.recorder)
        with self.assertRaises(runner.ComparisonError):
            runner.compare_exact_bytes(expected, b"beta\nalpha\n", "ordered", self.recorder)

    def test_cleanup_retains_failed_cases(self):
        failed = self.make_case("failed", {"x.out": b"data\n"}, status="FAIL")
        passed = self.make_case("passed", {"x.out": b"data\n"})
        runner.cleanup_case_workdirs([failed, passed], self.invocation_root, keep_all=False)
        self.assertTrue((self.invocation_root / "cases" / "failed").is_dir())
        self.assertFalse((self.invocation_root / "cases" / "passed").exists())
        self.assertTrue(failed["workdirs_retained"])
        self.assertFalse(passed["workdirs_retained"])

    def test_stream_comparison_is_lossless(self):
        self.assertEqual(runner.normalize_stdout(b"value\xff\r\n"), b"value\xff\r\n")
        self.assertNotEqual(
            runner.normalize_stdout(b"value\xff\r\n"),
            runner.normalize_stdout(b"value\xfe\n"),
        )
        with self.assertRaises(runner.ComparisonError):
            runner.compare_exact_bytes(
                b"value\xff\r\n",
                b"value\xfe\n",
                "invalid-stream-bytes",
                self.recorder,
            )

    def test_nep_timing_lines_are_the_only_extra_stdout_noise(self):
        data = (
            b"Time used for initialization = 0.123 s.\n"
            b"    Compilation time: 0.456 s.\n"
            b"kept line\n"
            b"Time used for training = 1.234 s.\n"
            b"Time used for predicting = 2.345 s.\n"
        )
        self.assertEqual(runner.normalize_stdout(data), b"kept line\n")

    def test_nep_jit_output_is_preserved(self):
        data = (
            b"Compile specialized NEP training kernels with NVRTC (sm_89).\n"
            b"    types=2, dim=80, neurons=30, n_max=(4,4), basis=(8,8), l_max=4.\n"
            b"Specialized NEP training kernels enabled (NVRTC).\n"
        )
        for ending in (b"\n", b"\r\n", b""):
            with self.subTest(ending=ending):
                output = data.rstrip(b"\n") + ending
                self.assertEqual(runner.normalize_stdout(output), output)
        for before, after in (
            (b" with NVRTC", b""),
            (b"sm_89", b"sm_80"),
            (b"neurons=30", b"neurons=(30,0)"),
            (b"neurons=30", b"neurons=31"),
            (b"Specialized NEP training kernels enabled (NVRTC).\n", b""),
        ):
            with self.subTest(field=before):
                self.assertNotEqual(
                    runner.normalize_stdout(data),
                    runner.normalize_stdout(data.replace(before, after)),
                )

    def test_nep_program_stages_input_as_nep_in(self):
        source_dir = self.invocation_root / "sources" / "nep_input"
        source_dir.mkdir(parents=True)
        train = source_dir / "train.xyz"
        train.write_text("1\nminimal\nH 0 0 0\n", encoding="utf-8")
        nep_input = source_dir / "training.in"
        nep_input.write_text("type 1 H\n", encoding="utf-8")
        case = {
            "id": "nep_input",
            "program": "nep",
            "fixture": "minimal_nep",
            "input": self.package_source(nep_input),
        }
        manifest = {
            "fixtures": {
                "minimal_nep": {
                    "stage": [
                        {"source": self.package_source(train), "target": "train.xyz"}
                    ]
                }
            }
        }
        workdir, _ = runner.prepare_workdir(
            case,
            manifest,
            "baseline",
            self.invocation_root,
            runner.PACKAGE_ROOT,
        )
        self.assertTrue((workdir / "nep.in").is_file())
        self.assertFalse((workdir / "run.in").exists())

    def test_numeric_comparison_preserves_structure_and_reports_all_outputs(self):
        runner.compare_numeric_text(
            "value 1.0000000\n",
            "value 1.0000001\n",
            "within-tolerance",
            0.0,
            2.0e-7,
            self.recorder,
        )
        with self.assertRaises(runner.ComparisonError):
            runner.compare_numeric_text(
                "energy=-16011.0\n",
                "energy=-16010.999\n",
                "energy-drift",
                0.0,
                5.0e-6,
                self.recorder,
            )

        case_id = "numeric_structure"
        runs = {}
        for role in ("baseline", "candidate"):
            workdir = self.invocation_root / "cases" / case_id / role
            capture_dir = self.invocation_root / "captures" / case_id / role
            workdir.mkdir(parents=True)
            capture_dir.mkdir(parents=True)
            (capture_dir / "stdout.txt").write_bytes(b"")
            (capture_dir / "stderr.txt").write_bytes(b"")
            runs[role] = {
                "workdir": str(workdir),
                "returncode": 0,
                "generated_files": ["exact.out", "numeric.out"],
                "stdout_path": str(capture_dir / "stdout.txt"),
                "stderr_path": str(capture_dir / "stderr.txt"),
            }
        baseline_dir = Path(runs["baseline"]["workdir"])
        candidate_dir = Path(runs["candidate"]["workdir"])
        (baseline_dir / "numeric.out").write_bytes(b"1\r\n")
        (candidate_dir / "numeric.out").write_bytes(b"1\n")
        (baseline_dir / "exact.out").write_bytes(b"left\n")
        (candidate_dir / "exact.out").write_bytes(b"right\n")
        case = {
            "id": case_id,
            "comparisons": {
                "numeric.out": {
                    "mode": "numeric",
                    "rtol": 0.0,
                    "atol": 1.0,
                    "reason": "test-only tolerance",
                }
            },
        }
        with self.assertRaises(runner.ComparisonError) as context:
            runner.compare_run_pair(
                runs["baseline"], runs["candidate"], case, self.recorder
            )
        self.assertIn("exact.out", str(context.exception))
        self.assertIn("numeric.out", str(context.exception))
        self.assertEqual(len(list((self.invocation_root / "diffs").glob("*.diff"))), 2)

    def test_timeout_is_bounded_and_private_capture_exposes_name_collision(self):
        executable, case, manifest = self.minimal_run_case(
            "timeout_case",
            """#!/usr/bin/env python3
import os
import time
open("stdout.txt", "wb").write(b"executable-owned\\n")
pid = os.fork()
if pid == 0:
    os.setsid()
    open("child.pid", "w").write(str(os.getpid()))
    time.sleep(10)
    os._exit(0)
time.sleep(10)
""",
        )
        manifest["defaults"]["timeout_s"] = 0.05
        started = time.monotonic()
        result = runner.run_once(
            executable,
            case,
            manifest,
            "baseline",
            self.invocation_root,
            runner.PACKAGE_ROOT,
            {},
            1.0,
        )
        elapsed = time.monotonic() - started
        self.assertTrue(result["timed_out"])
        self.assertLess(elapsed, 0.8)
        self.assertIn("stdout.txt", result["generated_files"])
        self.assertNotEqual(
            Path(result["stdout_path"]), Path(result["workdir"]) / "stdout.txt"
        )

        child_pid_path = Path(result["workdir"]) / "child.pid"
        if child_pid_path.is_file():
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))
            stat_path = Path("/proc") / str(child_pid) / "stat"
            if stat_path.is_file():
                state = stat_path.read_text(encoding="utf-8").split(")", 1)[1].split()[0]
                self.assertEqual(state, "Z")

    def test_mutable_input_may_be_modified_but_not_deleted(self):
        executable, case, manifest = self.minimal_run_case(
            "deleted_input_case",
            """#!/usr/bin/env python3
from pathlib import Path
Path("run.in").unlink()
raise SystemExit(1)
""",
            mutable_inputs=["run.in"],
        )
        result = runner.run_once(
            executable,
            case,
            manifest,
            "baseline",
            self.invocation_root,
            runner.PACKAGE_ROOT,
            {},
            1.0,
        )
        self.assertIn("missing:run.in", result["unauthorized_input_changes"])

    def test_mutable_inputs_are_compared_across_roles(self):
        case_id = "mutable_comparison"
        runs = {}
        for role, content in (("baseline", b"left\n"), ("candidate", b"right\n")):
            workdir = self.invocation_root / "cases" / case_id / role
            capture_dir = self.invocation_root / "captures" / case_id / role
            workdir.mkdir(parents=True)
            capture_dir.mkdir(parents=True)
            (workdir / "run.in").write_bytes(content)
            stdout_path = capture_dir / "stdout.txt"
            stderr_path = capture_dir / "stderr.txt"
            stdout_path.write_bytes(b"")
            stderr_path.write_bytes(b"")
            runs[role] = {
                "workdir": str(workdir),
                "returncode": 0,
                "generated_files": [],
                "stdout_path": str(stdout_path),
                "stderr_path": str(stderr_path),
            }

        case = {"id": case_id, "mutable_inputs": ["run.in"]}
        with self.assertRaises(runner.ComparisonError) as context:
            runner.compare_run_pair(
                runs["baseline"], runs["candidate"], case, self.recorder
            )
        self.assertIn("mutable:run.in", str(context.exception))

    def test_successful_exit_still_enforces_output_inventory(self):
        workdir = self.invocation_root / "cases" / "unexpected_inventory" / "baseline"
        capture_dir = self.invocation_root / "captures" / "unexpected_inventory" / "baseline"
        workdir.mkdir(parents=True)
        capture_dir.mkdir(parents=True)
        (workdir / "undeclared.out").write_text("unexpected\n", encoding="utf-8")
        stdout_path = capture_dir / "stdout.txt"
        stderr_path = capture_dir / "stderr.txt"
        stdout_path.write_bytes(b"")
        stderr_path.write_bytes(b"")
        case = {
            "id": "unexpected_inventory",
            "expect": "success",
            "outputs": [],
        }
        result = {
            "role": "baseline",
            "workdir": str(workdir),
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "returncode": 0,
            "timed_out": False,
            "unsafe_workdir_entries": [],
            "unauthorized_input_changes": [],
            "generated_files": ["undeclared.out"],
        }
        with self.assertRaisesRegex(runner.ComparisonError, "generated-file inventory"):
            runner.validate_run_result(result, case)

    def test_identical_nonzero_exits_fail_on_both_sides(self):
        executable, case, manifest = self.minimal_run_case(
            "invalid_on_both_sides",
            "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('invalid spacing\\n')\nraise SystemExit(1)\n",
        )
        case.update(description="Unexpected nonzero exit", stderr_contains="invalid spacing")
        with redirect_stdout(io.StringIO()):
            result = runner.execute_case(
                case, manifest, executable, executable, self.invocation_root,
                runner.PACKAGE_ROOT, {}, 1.0, self.recorder,
            )
        self.assertEqual(result["status"], "FAIL", result["errors"])
        self.assertEqual(set(result["runs"]), {"baseline", "candidate"})
        self.assertFalse(result["cross_version_compared"])
        self.assertEqual(len(result["errors"]), 2)
        for role in ("baseline", "candidate"):
            self.assertTrue(any(f":{role}: expected exit 0" in error for error in result["errors"]))

    def test_generated_symlinks_are_rejected(self):
        workdir = self.invocation_root / "unsafe"
        workdir.mkdir()
        (workdir / "outside").symlink_to(Path("/etc/passwd"))
        files, unsafe = runner.inspect_workdir(workdir)
        self.assertEqual(files, set())
        self.assertEqual(unsafe, ["symlink:outside"])

    def test_structural_parsers_reject_nonfinite_or_nonnumeric_data(self):
        with self.assertRaises(runner.ComparisonError):
            runner.validate_xyz_output("1\nframe\nCu x 0 0\n", "xyz")
        with self.assertRaises(runner.ComparisonError):
            runner.validate_csv_output("a,b\n1,nan\n", "csv")
        with self.assertRaises(runner.ComparisonError):
            runner.validate_yaml_output("value: inf\n", "yaml")
        with self.assertRaises(runner.ComparisonError):
            runner.compare_numeric_text(
                "1e999\n", "1e999\n", "numeric", 0.0, 0.0, self.recorder
            )
        text_output = self.invocation_root / "nonfinite.out"
        text_output.write_text("1.0 nan\n", encoding="utf-8")
        with self.assertRaises(runner.ComparisonError):
            runner.validate_generated_output(text_output, "nonfinite.out", "text")
        text_output.write_text("1 2\n", encoding="utf-8")
        runner.validate_generated_output(text_output, "ordinary.out", "text")
        text_output.write_text("1e999\n", encoding="utf-8")
        with self.assertRaises(runner.ComparisonError):
            runner.validate_generated_output(text_output, "overflow.out", "text")

    def test_numeric_comparison_reports_tolerance_and_rejects_real_differences(self):
        result = runner.compare_numeric_text(
            "value 1.0000000\n", "value 1.0000001\n", "within-tolerance",
            0, 2e-7, self.recorder,
        )
        self.assertEqual(result["atol"], 2e-7)
        with self.assertRaises(runner.ComparisonError):
            runner.compare_numeric_text(
                "value 1.0000000\n", "value 1.1\n", "outside-tolerance",
                0, 2e-7, self.recorder,
            )

    def test_pppm_tensor_bounds_are_field_specific(self):
        case_id = "qnep_pppm_future_bec"
        case, = runner.select_cases(runner.read_manifest_data(), "full", [case_id])
        xyz = ('1\nTime=1 energy=2 virial="0 0 0 0 0 0 0 0 0" stress="0 0 0 0 0 0 0 0 0" '
               'Properties=species:S:1:pos:R:3:bec:R:9:virial:R:9\nBa' + ' 0' * 21 + '\n')
        thermo = ("# num_atoms 1\n# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n"
                  + " 0" * 18 + "\n")
        outputs = {"bec.xyz": (xyz * 2).encode(), "thermo.out": (thermo * 2).encode()}
        runs = self.make_case(case_id, outputs)["runs"]
        stream = self.invocation_root / "empty.out"
        stream.touch()
        for run in runs.values():
            run.update(returncode=0, generated_files=list(outputs), stdout_path=stream, stderr_path=stream)
        candidate = Path(runs["candidate"]["workdir"])
        for name, text, field, field_limit, exceptions in (
            ("bec.xyz", xyz, "virial_atol", 1e-4, range(4, 13)),
            ("thermo.out", thermo, "pressure_atol", 1.2e-6, range(5, 11)),
        ):
            rule = case["comparisons"][name]
            self.assertEqual(rule[field], field_limit)
            count = len(runner.NUMBER_RE.findall(text))
            expected = {i + offset: field_limit for offset in (0, count) for i in exceptions}
            self.assertEqual(runner.tensor_field_bounds(text * 2, rule), expected)
            with self.assertRaises(runner.ConfigurationError):
                runner.validate_comparisons({name: rule}, {name}, "other")
            for column, shift, accepted in (
                (exceptions[0], field_limit * 0.6, True),
                (exceptions[-1], field_limit * 1.1, False),
                (exceptions[0] - 1, field_limit * 0.6, False),
                (exceptions[-1] + 1, field_limit * 0.6, False),
                (count, field_limit * 0.6, False),
            ):
                match = list(runner.NUMBER_RE.finditer(text))[column - 1]
                updated = text[:match.start()] + str(float(match[0]) + shift) + text[match.end():]
                (candidate / name).write_text(text + updated)
                if accepted:
                    result = runner.compare_run_pair(runs["baseline"], runs["candidate"], case, self.recorder)
                    self.assertEqual(result[name][field], field_limit)
                else:
                    with self.assertRaisesRegex(runner.ComparisonError, "numeric field"):
                        runner.compare_run_pair(runs["baseline"], runs["candidate"], case, self.recorder)
            (candidate / name).write_text(text * 2)

    def make_pppm_case(self, case_id):
        executable, case, manifest = self.minimal_run_case(
            case_id,
            "#!/usr/bin/env python3\n"
            "from pathlib import Path\n"
            "print('PPPM mesh: 16 x 16 x 16 (target spacing 1 A; actual spacing 0.5 0.5 0.5 A).')\n"
            "print('finished')\n"
            "Path('data.out').write_text('value 1.0000000\\n')\n",
        )
        case.update(description="PPPM stdout/output comparison", expect="success",
                    stdout_contains="finished", outputs=["data.out"])
        return executable, case, manifest

    def test_same_executable_pppm_self_comparison(self):
        executable, case, manifest = self.make_pppm_case("pppm_self_comparison")
        with redirect_stdout(io.StringIO()):
            result = runner.execute_case(
                case, manifest, executable, executable, self.invocation_root,
                runner.PACKAGE_ROOT, {}, 1.0, self.recorder,
            )
        self.assertEqual(result["status"], "PASS", result["errors"])
        self.assertTrue(result["cross_version_compared"])
        self.assertEqual(result["metrics"]["stdout"]["mode"], "exact")

    def test_pppm_mesh_stdout_difference_fails_on_either_side(self):
        for bad_role in ("baseline", "candidate"):
            with self.subTest(role=bad_role):
                executable, case, manifest = self.make_pppm_case("bad_mesh_" + bad_role)
                bad = executable.with_name("bad_mesh.py")
                bad.write_text(executable.read_text().replace("16 x 16 x 16", "18 x 16 x 16"))
                bad.chmod(0o755)
                baseline, candidate = (bad, executable) if bad_role == "baseline" else (executable, bad)
                with redirect_stdout(io.StringIO()):
                    result = runner.execute_case(
                        case, manifest, baseline, candidate, self.invocation_root,
                        runner.PACKAGE_ROOT, {}, 1.0, self.recorder,
                    )
                self.assertEqual(result["status"], "FAIL")
                self.assertTrue(any(":stdout:" in e for e in result["errors"]))

    def test_pppm_result_regression_still_fails(self):
        executable, case, manifest = self.make_pppm_case("pppm_result_regression")
        candidate = executable.with_name("changed_result.py")
        candidate.write_text(executable.read_text().replace("value 1.0000000", "value 1.0100000"))
        candidate.chmod(0o755)
        case["comparisons"] = {
            "data.out": {"mode": "numeric", "rtol": 0, "atol": 1e-7, "reason": "test bound"}
        }
        with redirect_stdout(io.StringIO()):
            result = runner.execute_case(
                case, manifest, executable, candidate, self.invocation_root,
                runner.PACKAGE_ROOT, {}, 1.0, self.recorder,
            )
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["cross_version_compared"])
        self.assertTrue(any("data.out" in e for e in result["errors"]))

    def test_version_banner_normalization_preserves_other_text(self):
        old = b"*                     version 5.8                             *\nfinished\n"
        new = b"*                     version 5.9                             *\nfinished\n"
        self.assertEqual(runner.normalize_stdout(old), runner.normalize_stdout(new))
        changed = new.replace(b"finished", b"failed")
        self.assertNotEqual(runner.normalize_stdout(old), runner.normalize_stdout(changed))
        diagnostic = b"Error: version 5.9 is unsupported\n"
        self.assertEqual(runner.normalize_stdout(diagnostic), diagnostic)


if __name__ == "__main__":
    unittest.main()
