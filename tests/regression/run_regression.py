#!/usr/bin/env python3
"""Run strict baseline/candidate GPUMD/NEP regression tests.

Each selected case is run exactly once with the baseline executable and once
with the candidate executable. The runner uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import fnmatch
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parent
# Support direct script execution as well as pytest imports from either suite.
sys.path.insert(0, str(PACKAGE_ROOT.parent.parent))
from tests.common.output_checks import (
    NUMBER_RE, ComparisonError, compare_exact_bytes, compare_numeric_text, normalize_stderr,
    normalize_stdout, sha256_bytes, sha256_file, validate_csv_output,
    validate_generated_output, validate_xyz_output, validate_yaml_output,
)

from tests.common.runtime import resolve_device_environment

MANIFEST_PATH = PACKAGE_ROOT / "manifest.json"
WORK_ROOT = PACKAGE_ROOT / ".work"
REPORT_DIR = PACKAGE_ROOT / "reports"

CASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]*$")


class ConfigurationError(RuntimeError):
    """The test package, manifest, or command-line invocation is invalid."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def require_inside(path: Path, parent: Path, description: str) -> None:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError as exc:
        raise ConfigurationError(f"{description} escapes {parent}: {path}") from exc


def validate_relative_target(value: str, description: str) -> None:
    target = Path(value)
    if target.is_absolute() or ".." in target.parts or value in ("", "."):
        raise ConfigurationError(f"{description} must be a safe relative path: {value!r}")


def resolve_source(specification: str, repo_root: Path, description: str) -> Path:
    if not isinstance(specification, str):
        raise ConfigurationError(f"{description} source must be a string")
    prefix, separator, value = specification.partition(":")
    if not separator or prefix not in ("repo", "package"):
        raise ConfigurationError(
            f"{description} source must start with 'repo:' or 'package:'"
        )
    validate_relative_target(value, f"{description} source")
    root = repo_root if prefix == "repo" else PACKAGE_ROOT
    path = (root / value).resolve()
    require_inside(path, root, f"{description} source")
    if not path.exists():
        raise ConfigurationError(f"{description} source does not exist: {specification}")
    return path


def read_manifest_file(path: Path) -> Dict[str, Any]:
    def reject_duplicate_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ConfigurationError(f"Duplicate JSON key in {path}: {key!r}")
            result[key] = value
        return result

    try:
        result = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ConfigurationError(f"Manifest must be a JSON object: {path}")
    return result


def read_manifest_data() -> Dict[str, Any]:
    """Combine shared settings and the two executable-specific manifests."""
    manifest = read_manifest_file(MANIFEST_PATH)
    if set(manifest) != {"schema_version", "defaults"}:
        raise ConfigurationError(
            f"{MANIFEST_PATH} must contain exactly schema_version and defaults"
        )
    manifest.update(fixtures={}, cases=[])
    for program in ("gpumd", "nep"):
        path = PACKAGE_ROOT / program / "manifest.json"
        section = read_manifest_file(path)
        keys = {"fixtures", "cases"}
        if program == "gpumd":
            keys.update({"required_ensemble_keywords", "known_manual_gaps"})
        if set(section) != keys:
            raise ConfigurationError(f"{path} must contain exactly {sorted(keys)}")
        if not isinstance(section["fixtures"], dict) or not isinstance(section["cases"], list):
            raise ConfigurationError(f"{path} requires a fixtures object and a cases list")
        duplicates = set(manifest["fixtures"]) & set(section["fixtures"])
        if duplicates:
            raise ConfigurationError(f"Duplicate fixture name(s): {sorted(duplicates)}")
        for case in section["cases"]:
            if not isinstance(case, dict) or case.get("program", "gpumd") != program:
                raise ConfigurationError(f"{path} may contain only {program} cases")
        manifest["fixtures"].update(section.pop("fixtures"))
        manifest["cases"].extend(section.pop("cases"))
        manifest.update(section)
    return manifest


def validate_stage(
    stage: Any, owner: str, repo_root: Path, allow_empty: bool = False
) -> None:
    if not isinstance(stage, list) or (not stage and not allow_empty):
        qualifier = "a list" if allow_empty else "a non-empty list"
        raise ConfigurationError(f"{owner} stage must be {qualifier}")
    targets: Set[str] = set()
    for item in stage:
        if not isinstance(item, dict) or set(item) != {"source", "target"}:
            raise ConfigurationError(f"{owner} stage entries require exactly source and target")
        source = item["source"]
        target = item["target"]
        if not isinstance(target, str):
            raise ConfigurationError(f"{owner} stage target must be a string")
        resolve_source(source, repo_root, owner)
        validate_relative_target(target, f"{owner} target")
        if target in targets:
            raise ConfigurationError(f"{owner} has duplicate target: {target}")
        targets.add(target)


def effective_commands(input_path: Path, case_id: str) -> List[List[str]]:
    try:
        lines = input_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(f"Cannot read input for case {case_id}: {exc}") from exc
    commands: List[List[str]] = []
    for raw_line in lines:
        fields = raw_line.split()
        for index, field in enumerate(fields):
            if field.startswith("#"):
                fields = fields[:index]
                break
        if fields:
            commands.append(fields)
    return commands


def validate_input_command_order(input_path: Path, case_id: str, style: str) -> None:
    commands = effective_commands(input_path, case_id)
    keywords = [fields[0] for fields in commands]
    if "potential" not in keywords:
        raise ConfigurationError(
            f"Case {case_id} must contain at least one effective potential command"
        )

    replicate_indices = [i for i, keyword in enumerate(keywords) if keyword == "replicate"]
    if len(replicate_indices) > 1:
        raise ConfigurationError(f"Case {case_id} contains more than one replicate command")
    if replicate_indices and replicate_indices[0] != 0:
        raise ConfigurationError(
            f"Case {case_id} must place replicate at the first effective command"
        )

    # Compatibility cases relax placement of run settings and Actions around
    # ensemble and may append another potential between completed runs. The
    # replicate and one-global-command rules still apply.

    for keyword in ("dftd3", "kspace"):
        if keywords.count(keyword) > 1:
            raise ConfigurationError(
                f"Case {case_id} contains more than one {keyword} command"
            )

    first_run = keywords.index("run") if "run" in keywords else len(keywords)
    potential_indices = [i for i, keyword in enumerate(keywords) if keyword == "potential"]
    if potential_indices and style == "canonical":
        if max(potential_indices) >= first_run:
            raise ConfigurationError(
                f"Case {case_id} must place all potential commands before the first run"
            )
        for index in range(min(potential_indices), max(potential_indices) + 1):
            if keywords[index] != "potential":
                raise ConfigurationError(
                    f"Case {case_id} potential commands must form one contiguous block"
                )
    elif potential_indices and min(potential_indices) >= first_run:
        raise ConfigurationError(
            f"Case {case_id} must place its first potential before the first run"
        )
    first_ensemble = keywords.index("ensemble") if "ensemble" in keywords else len(keywords)
    if "velocity" in keywords[min(first_ensemble, first_run):]:
        raise ConfigurationError(f"Case {case_id} must place velocity before the first ensemble or run")


def ensemble_keywords(path: Path, case_id: str) -> List[str]:
    return [
        fields[1]
        for fields in effective_commands(path, case_id)
        if len(fields) >= 2 and fields[0] == "ensemble"
    ]


def validate_expectation(case: Mapping[str, Any], owner: str) -> None:
    if case.get("expect") != "success":
        raise ConfigurationError(f"{owner}.expect must be success")
    for stream in ("stdout_contains", "stderr_contains"):
        if stream in case and (not isinstance(case[stream], str) or not case[stream]):
            raise ConfigurationError(f"{owner}.{stream} must be a non-empty string")


def validate_comparisons(comparisons: Any, outputs: Set[str], case_id: str) -> None:
    if not isinstance(comparisons, dict):
        raise ConfigurationError(f"Case {case_id} comparisons must be an object")
    unknown_outputs = set(comparisons) - outputs
    if unknown_outputs:
        raise ConfigurationError(
            f"Case {case_id} comparisons names undeclared output(s): {sorted(unknown_outputs)}"
        )
    for output, comparison in comparisons.items():
        tolerances = {"rtol", "atol"}
        if case_id == "qnep_pppm_future_bec":
            if output == "bec.xyz":
                tolerances.add("virial_atol")
            elif output == "thermo.out":
                tolerances.add("pressure_atol")
        required_keys = {"mode", "reason"} | tolerances
        if not isinstance(comparison, dict) or set(comparison) != required_keys:
            raise ConfigurationError(
                f"Case {case_id} comparison for {output} must contain {sorted(required_keys)}"
            )
        if comparison["mode"] != "numeric":
            raise ConfigurationError(
                f"Case {case_id} comparison for {output} only supports "
                "mode 'numeric'"
            )
        for tolerance in tolerances:
            value = comparison[tolerance]
            if (
                not is_finite_number(value)
                or value < 0
            ):
                raise ConfigurationError(
                    f"Case {case_id} comparison {output}.{tolerance} must be non-negative"
                )
        if not isinstance(comparison["reason"], str) or not comparison["reason"].strip():
            raise ConfigurationError(
                f"Case {case_id} comparison {output}.reason must be non-empty"
            )


def validate_manifest(manifest: Mapping[str, Any], repo_root: Path) -> None:
    allowed_top = {
        "schema_version",
        "defaults",
        "required_ensemble_keywords",
        "fixtures",
        "cases",
        "known_manual_gaps",
    }
    unknown_top = set(manifest) - allowed_top
    if unknown_top:
        raise ConfigurationError(f"Unknown manifest key(s): {sorted(unknown_top)}")
    if manifest.get("schema_version") != 1:
        raise ConfigurationError("manifest schema_version must be 1")

    defaults = manifest.get("defaults")
    if not isinstance(defaults, dict) or set(defaults) != {"timeout_s"}:
        raise ConfigurationError("defaults must contain exactly timeout_s")
    timeout_s = defaults["timeout_s"]
    if (
        not is_finite_number(timeout_s)
        or timeout_s <= 0
    ):
        raise ConfigurationError("defaults.timeout_s must be positive")

    required = manifest.get("required_ensemble_keywords")
    if (
        not isinstance(required, list)
        or not required
        or not all(isinstance(value, str) and value for value in required)
        or len(required) != len(set(required))
    ):
        raise ConfigurationError(
            "required_ensemble_keywords must be a non-empty unique string list"
        )

    gaps = manifest.get("known_manual_gaps")
    if not isinstance(gaps, list) or not all(
        isinstance(gap, str) and gap for gap in gaps
    ):
        raise ConfigurationError("known_manual_gaps must be a list of non-empty strings")

    fixtures = manifest.get("fixtures")
    if not isinstance(fixtures, dict) or not fixtures:
        raise ConfigurationError("fixtures must be a non-empty object")
    for name, fixture in fixtures.items():
        if not CASE_ID_RE.fullmatch(name):
            raise ConfigurationError(f"Invalid fixture name: {name!r}")
        if not isinstance(fixture, dict) or set(fixture) != {"stage"}:
            raise ConfigurationError(f"Fixture {name} must contain exactly a stage list")
        validate_stage(fixture["stage"], f"fixture {name}", repo_root)

    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ConfigurationError("cases must be a non-empty list")
    allowed_case = {
        "id",
        "program",
        "description",
        "suites",
        "fixture",
        "stage",
        "input",
        "input_style",
        "covers",
        "expect",
        "outputs",
        "timeout_s",
        "stdout_contains",
        "stderr_contains",
        "mutable_inputs",
        "comparisons",
        "allow_empty_outputs",
    }
    ids: Set[str] = set()
    full_coverage: Set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ConfigurationError("Each case must be an object")
        case_id = case.get("id")
        unknown = set(case) - allowed_case
        if unknown:
            raise ConfigurationError(
                f"Case {case_id or '<unknown>'} has unknown key(s): {sorted(unknown)}"
            )
        if not isinstance(case_id, str) or not CASE_ID_RE.fullmatch(case_id):
            raise ConfigurationError(f"Invalid case id: {case_id!r}")
        if case_id in ids:
            raise ConfigurationError(f"Duplicate case id: {case_id}")
        ids.add(case_id)

        program = case.get("program", "gpumd")
        if program not in ("gpumd", "nep"):
            raise ConfigurationError(
                f"Case {case_id} program must be gpumd or nep"
            )

        description = case.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ConfigurationError(f"Case {case_id} description must be non-empty")
        fixture_name = case.get("fixture")
        if fixture_name not in fixtures:
            raise ConfigurationError(
                f"Case {case_id} references unknown fixture {fixture_name!r}"
            )

        suites = case.get("suites")
        if (
            not isinstance(suites, list)
            or not suites
            or not all(isinstance(value, str) and CASE_ID_RE.fullmatch(value) for value in suites)
            or len(suites) != len(set(suites))
        ):
            raise ConfigurationError(f"Case {case_id} suites is invalid")
        if "full" not in suites:
            raise ConfigurationError(
                f"Case {case_id} must belong to the full suite"
            )

        covers = case.get("covers", [])
        if (
            not isinstance(covers, list)
            or not all(isinstance(value, str) and TAG_RE.fullmatch(value) for value in covers)
            or len(covers) != len(set(covers))
        ):
            raise ConfigurationError(f"Case {case_id} covers must be unique valid tags")

        style = case.get("input_style", "canonical")
        if program == "gpumd":
            if style not in ("canonical", "compatibility"):
                raise ConfigurationError(
                    f"Case {case_id} input_style must be canonical or compatibility"
                )
        elif "input_style" in case:
            raise ConfigurationError(
                f"Case {case_id} input_style is only valid for gpumd cases"
            )
        input_path = resolve_source(case.get("input"), repo_root, f"case {case_id} input")
        if not input_path.is_file():
            raise ConfigurationError(f"Case {case_id} input is not a file: {input_path}")
        if program == "gpumd":
            validate_input_command_order(input_path, case_id, style)
            if "full" in suites:
                full_coverage.update(ensemble_keywords(input_path, case_id))

        validate_expectation(case, f"Case {case_id}")
        outputs = case.get("outputs", [])
        if (
            not isinstance(outputs, list)
            or not all(isinstance(output, str) for output in outputs)
            or len(outputs) != len(set(outputs))
        ):
            raise ConfigurationError(f"Case {case_id} outputs must be a unique string list")
        for output in outputs:
            validate_relative_target(output, f"Case {case_id} output")
        for index, left in enumerate(outputs):
            left_parts = Path(left).parts
            for right in outputs[index + 1 :]:
                right_parts = Path(right).parts
                common = min(len(left_parts), len(right_parts))
                if left_parts[:common] == right_parts[:common]:
                    raise ConfigurationError(
                        f"Case {case_id} has overlapping outputs: {left!r}, {right!r}"
                    )
        if not outputs and not case.get("stdout_contains"):
            raise ConfigurationError(f"Successful case {case_id} must declare outputs or a stdout diagnostic")
        if "comparisons" in case:
            validate_comparisons(case["comparisons"], set(outputs), case_id)

        allow_empty_outputs = case.get("allow_empty_outputs", [])
        if (
            not isinstance(allow_empty_outputs, list)
            or not all(isinstance(output, str) for output in allow_empty_outputs)
            or len(allow_empty_outputs) != len(set(allow_empty_outputs))
        ):
            raise ConfigurationError(
                f"Case {case_id} allow_empty_outputs must be a unique string list"
            )
        unknown_empty_outputs = set(allow_empty_outputs) - set(outputs)
        if unknown_empty_outputs:
            raise ConfigurationError(
                f"Case {case_id} allow_empty_outputs names undeclared output(s): "
                f"{sorted(unknown_empty_outputs)}"
            )

        if "timeout_s" in case:
            value = case["timeout_s"]
            if (
                not is_finite_number(value)
                or value <= 0
            ):
                raise ConfigurationError(f"Case {case_id} timeout_s must be positive")

        if "stage" in case:
            validate_stage(case["stage"], f"case {case_id}", repo_root)
        fixture_targets = [item["target"] for item in fixtures[fixture_name]["stage"]]
        case_targets = [item["target"] for item in case.get("stage", [])]
        combined_targets = fixture_targets + case_targets
        combined_stage_items = list(fixtures[fixture_name]["stage"]) + list(
            case.get("stage", [])
        )
        if len(combined_targets) != len(set(combined_targets)):
            raise ConfigurationError(f"Case {case_id} has a stage target collision")
        for index, left in enumerate(combined_targets):
            left_parts = Path(left).parts
            for right in combined_targets[index + 1 :]:
                right_parts = Path(right).parts
                common = min(len(left_parts), len(right_parts))
                if left_parts[:common] == right_parts[:common]:
                    raise ConfigurationError(
                        f"Case {case_id} has overlapping stage targets: {left!r}, {right!r}"
                    )
        staged_directory_targets = {
            item["target"]
            for item in combined_stage_items
            if resolve_source(
                item["source"], repo_root, f"case {case_id} potential source"
            ).is_dir()
        }
        if program == "gpumd":
            for fields in effective_commands(input_path, case_id):
                if fields[0] != "potential":
                    continue
                if len(fields) < 2:
                    raise ConfigurationError(
                        f"Case {case_id} potential command must name a staged file"
                    )
                potential_path = fields[1]
                validate_relative_target(
                    potential_path, f"Case {case_id} potential file"
                )
                is_staged = potential_path in combined_targets or any(
                    Path(potential_path).is_relative_to(Path(directory_target))
                    for directory_target in staged_directory_targets
                )
                if not is_staged:
                    raise ConfigurationError(
                        f"Case {case_id} potential file is not staged: {potential_path!r}"
                    )
        reserved = {"run.in", "nep.in", "stdout.txt", "stderr.txt"}
        if set(combined_targets) & reserved:
            raise ConfigurationError(f"Case {case_id} stages a runner-reserved filename")
        if set(outputs) & reserved:
            raise ConfigurationError(f"Case {case_id} output uses a runner-reserved filename")
        for output in outputs:
            output_parts = Path(output).parts
            for target in combined_targets:
                target_parts = Path(target).parts
                common = min(len(output_parts), len(target_parts))
                if output_parts[:common] == target_parts[:common]:
                    raise ConfigurationError(
                        f"Case {case_id} output {output!r} overlaps staged target {target!r}"
                    )

        mutable_inputs = case.get("mutable_inputs", [])
        if (
            not isinstance(mutable_inputs, list)
            or not all(isinstance(path, str) for path in mutable_inputs)
            or len(mutable_inputs) != len(set(mutable_inputs))
        ):
            raise ConfigurationError(
                f"Case {case_id} mutable_inputs must be a unique string list"
            )
        for path in mutable_inputs:
            validate_relative_target(path, f"Case {case_id} mutable input")
        if program != "gpumd" and mutable_inputs:
            raise ConfigurationError(
                f"Case {case_id} mutable_inputs is only supported for gpumd cases"
            )
        if program == "gpumd":
            if mutable_inputs and "command:deposit" not in covers:
                raise ConfigurationError(
                    f"Case {case_id} mutable_inputs is only allowed for command:deposit"
                )
            if mutable_inputs and not any(
                fields[0] == "deposit" for fields in effective_commands(input_path, case_id)
            ):
                raise ConfigurationError(
                    f"Case {case_id} mutable_inputs requires an actual deposit command"
                )
        input_filename = "nep.in" if program == "nep" else "run.in"
        available_inputs = {input_filename} | set(combined_targets)
        undeclared_inputs = set(mutable_inputs) - available_inputs
        if undeclared_inputs:
            raise ConfigurationError(
                f"Case {case_id} mutable_inputs names unstaged path(s): "
                f"{sorted(undeclared_inputs)}"
            )

    missing = set(required) - full_coverage
    if missing:
        raise ConfigurationError(
            f"Full suite inputs miss ensemble keyword(s): {sorted(missing)}"
        )


def available_suites(manifest: Mapping[str, Any]) -> List[str]:
    cases = manifest.get("cases", [])
    if not isinstance(cases, list):
        return []
    return sorted(
        {
            suite
            for case in cases
            if isinstance(case, dict)
            for suite in case.get("suites", [])
            if isinstance(suite, str)
        }
    )


def parse_arguments(manifest: Mapping[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        required=True,
        help="Path to the GPUMD source repository used by repo: stage sources",
    )
    parser.add_argument("--suite", default="quick", help="Manifest suite to run")
    parser.add_argument(
        "--program", choices=("gpumd", "nep"), help="Run only cases for this executable"
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="GLOB",
        help="Run matching case id(s); may be repeated",
    )
    parser.add_argument("--baseline", help="Baseline executable path")
    parser.add_argument("--candidate", help="Candidate executable path")
    parser.add_argument("--baseline-nep", help="Baseline nep executable path")
    parser.add_argument("--candidate-nep", help="Candidate nep executable path")
    parser.add_argument(
        "--device",
        help="CUDA/HIP visible device id; defaults to the first already-visible device",
    )
    parser.add_argument("--timeout-scale", type=float, default=1.0)
    parser.add_argument("--keep-all", action="store_true", help="Retain passing workdirs")
    parser.add_argument("--list", action="store_true", help="List selected cases without running")
    parser.add_argument(
        "--check-manifest", action="store_true", help="Validate package structure without a GPU"
    )
    args = parser.parse_args()
    suites = available_suites(manifest)
    if args.suite not in suites:
        parser.error(f"unknown suite {args.suite!r}; choose from {', '.join(suites)}")
    return args


def resolve_command_path(value: str, repo_root: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def executable_metadata(path: Path) -> Dict[str, Any]:
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}


def copy_stage_item(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def inspect_workdir(directory: Path) -> Tuple[Set[str], List[str]]:
    files: Set[str] = set()
    unsafe: List[str] = []
    resolved_directory = directory.resolve()
    for path in directory.rglob("*"):
        relative_path = path.relative_to(directory).as_posix()
        if path.is_symlink():
            unsafe.append(f"symlink:{relative_path}")
            continue
        if path.is_dir():
            continue
        if not path.is_file():
            unsafe.append(f"nonregular:{relative_path}")
            continue
        try:
            path.resolve(strict=True).relative_to(resolved_directory)
        except (OSError, ValueError):
            unsafe.append(f"escape:{relative_path}")
            continue
        files.add(relative_path)
    return files, sorted(unsafe)


def prepare_workdir(
    case: Mapping[str, Any],
    manifest: Mapping[str, Any],
    role: str,
    invocation_root: Path,
    repo_root: Path,
) -> Tuple[Path, Dict[str, str]]:
    workdir = (invocation_root / "cases" / case["id"] / role).resolve()
    require_inside(workdir, invocation_root, "work directory")
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    stage_items: List[Mapping[str, str]] = []
    stage_items.extend(manifest["fixtures"][case["fixture"]]["stage"])
    stage_items.extend(case.get("stage", []))
    for item in stage_items:
        source = resolve_source(item["source"], repo_root, f"case {case['id']}")
        target = workdir / item["target"]
        require_inside(target, workdir, "staged target")
        if target.exists():
            raise ConfigurationError(f"Stage collision in {case['id']}: {item['target']}")
        copy_stage_item(source, target)

    input_path = resolve_source(case["input"], repo_root, f"case {case['id']} input")
    input_filename = "nep.in" if case.get("program", "gpumd") == "nep" else "run.in"
    shutil.copy2(input_path, workdir / input_filename)
    staged_files, unsafe = inspect_workdir(workdir)
    if unsafe:
        raise ConfigurationError(
            f"Case {case['id']} staging created unsafe path(s): {unsafe}"
        )
    hashes = {path: sha256_file(workdir / path) for path in staged_files}
    return workdir, hashes


def descendant_process_ids(root_pid: int) -> List[int]:
    if os.name == "nt" or not Path("/proc").is_dir():
        return []
    children: Dict[int, List[int]] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            stat = stat_path.read_text(encoding="utf-8")
            closing_parenthesis = stat.rfind(")")
            fields = stat[closing_parenthesis + 1 :].split()
            pid = int(stat_path.parent.name)
            parent_pid = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(parent_pid, []).append(pid)
    descendants: List[int] = []
    pending = list(children.get(root_pid, []))
    while pending:
        pid = pending.pop()
        descendants.append(pid)
        pending.extend(children.get(pid, []))
    return descendants


def terminate_process(process: subprocess.Popen[Any]) -> int:
    descendants = descendant_process_ids(process.pid)
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in reversed(descendants):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.kill()
    except ProcessLookupError:
        pass
    try:
        return process.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        return process.poll() if process.poll() is not None else -signal.SIGKILL


def run_once(
    executable: Path,
    case: Mapping[str, Any],
    manifest: Mapping[str, Any],
    role: str,
    invocation_root: Path,
    repo_root: Path,
    device_environment: Mapping[str, str],
    timeout_scale: float,
) -> Dict[str, Any]:
    workdir, staged_hashes = prepare_workdir(
        case, manifest, role, invocation_root, repo_root
    )
    timeout_s = float(case.get("timeout_s", manifest["defaults"]["timeout_s"])) * timeout_scale
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ConfigurationError(f"Case {case['id']} has a non-finite effective timeout")
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    environment["LANG"] = "C"
    environment["OMP_NUM_THREADS"] = "1"
    environment.update(device_environment)

    capture_dir = invocation_root / "captures" / case["id"] / role
    capture_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = capture_dir / "stdout.txt"
    stderr_path = capture_dir / "stderr.txt"
    started = time.monotonic()
    timed_out = False
    with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
        try:
            process = subprocess.Popen(
                [str(executable)],
                cwd=str(workdir),
                env=environment,
                stdout=stdout_handle,
                stderr=stderr_handle,
                start_new_session=(os.name != "nt"),
            )
        except OSError as exc:
            raise ConfigurationError(f"Cannot execute {executable}: {exc}") from exc
        try:
            returncode = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = terminate_process(process)
        except BaseException:
            terminate_process(process)
            raise
    duration_s = time.monotonic() - started

    files_after, unsafe_files = inspect_workdir(workdir)
    changes: List[str] = []
    after_hashes: Dict[str, Optional[str]] = {}
    for relative_path, before_hash in sorted(staged_hashes.items()):
        staged_path = workdir / relative_path
        if relative_path not in files_after:
            changes.append(f"missing:{relative_path}")
            after_hashes[relative_path] = None
        else:
            after_hash = sha256_file(staged_path)
            after_hashes[relative_path] = after_hash
            if after_hash != before_hash:
                changes.append(f"modified:{relative_path}")
    mutable_inputs = set(case.get("mutable_inputs", []))
    unauthorized = [
        change
        for change in changes
        if change.startswith("missing:")
        or change.split(":", 1)[1] not in mutable_inputs
    ]
    generated = files_after - set(staged_hashes)
    output_hashes = {
        path: sha256_file(workdir / path)
        for path in sorted(generated)
        if (workdir / path).is_file()
    }
    return {
        "role": role,
        "workdir": str(workdir),
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_s": duration_s,
        "generated_files": sorted(generated),
        "output_sha256": output_hashes,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
        "unsafe_workdir_entries": unsafe_files,
        "staged_input_sha256_before": staged_hashes,
        "staged_input_sha256_after": after_hashes,
        "staged_input_changes": changes,
        "unauthorized_input_changes": unauthorized,
    }


class DifferenceRecorder:
    def __init__(self, invocation_root: Path) -> None:
        self.root = invocation_root / "diffs"
        self.counter = 0

    def text_diff(
        self,
        label: str,
        left: str,
        right: str,
        left_name: str = "baseline",
        right_name: str = "candidate",
    ) -> str:
        self.counter += 1
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "difference"
        path = self.root / f"{self.counter:03d}-{safe_label}.diff"
        path.parent.mkdir(parents=True, exist_ok=True)
        diff = "".join(
            difflib.unified_diff(
                left.splitlines(keepends=True),
                right.splitlines(keepends=True),
                fromfile=f"{left_name}/{label}",
                tofile=f"{right_name}/{label}",
            )
        )
        if not diff:
            diff = (
                "Text differs but split-line rendering is identical.\n"
                f"baseline bytes: {left.encode('utf-8').hex()}\n"
                f"candidate bytes: {right.encode('utf-8').hex()}\n"
            )
        path.write_text(diff, encoding="utf-8")
        return str(path.relative_to(PACKAGE_ROOT))


def read_stream(path: Path) -> bytes:
    return path.read_bytes()


def tensor_field_bounds(text: str, comparison: Mapping[str, Any]) -> Dict[int, float]:
    if "virial_atol" not in comparison and "pressure_atol" not in comparison:
        return {}
    bounds = {}
    first = 1
    columns = []
    for line in text.splitlines():
        count = len(NUMBER_RE.findall(line))
        if "virial_atol" in comparison and line.startswith("Time="):
            match = re.search(r'\svirial="([^"]+)"', line)
            if not match or len(NUMBER_RE.findall(match[1])) != 9:
                raise ComparisonError("Expected nine total virial components in the XYZ header")
            start = first + len(NUMBER_RE.findall(line, 0, match.start(1)))
            for index in range(start, start + 9):
                bounds[index] = comparison["virial_atol"]
        elif "pressure_atol" in comparison:
            if line.startswith("# columns "):
                columns = line.split()[2:]
            elif line.strip() and not line.startswith("#"):
                if count != 18 or columns[3:9] != ["sxx", "syy", "szz", "syz", "sxz", "sxy"]:
                    raise ComparisonError("Expected six pressure components in an 18-column thermo row")
                for index in range(first + 3, first + 9):
                    bounds[index] = comparison["pressure_atol"]
        first += count
    if not bounds:
        raise ComparisonError("Missing tensor fields for the declared comparison")
    return bounds


def compare_run_pair(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    case: Mapping[str, Any],
    recorder: DifferenceRecorder,
) -> Dict[str, Any]:
    baseline_dir = Path(baseline["workdir"])
    candidate_dir = Path(candidate["workdir"])
    label = case["id"]
    metrics: Dict[str, Any] = {}

    if baseline["returncode"] != candidate["returncode"]:
        raise ComparisonError(
            f"{label}: return code differs "
            f"({baseline['returncode']} != {candidate['returncode']})"
        )
    if baseline["generated_files"] != candidate["generated_files"]:
        baseline_only = sorted(
            set(baseline["generated_files"]) - set(candidate["generated_files"])
        )
        candidate_only_files = sorted(
            set(candidate["generated_files"]) - set(baseline["generated_files"])
        )
        raise ComparisonError(
            f"{label}: generated-file inventory differs; "
            f"baseline-only={baseline_only}, candidate-only={candidate_only_files}"
        )

    comparisons = case.get("comparisons", {})
    comparison_errors: List[str] = []
    for output in baseline["generated_files"]:
        baseline_path = baseline_dir / output
        candidate_path = candidate_dir / output
        comparison = comparisons.get(output)
        try:
            if comparison is None:
                metrics[output] = compare_exact_bytes(
                    baseline_path.read_bytes(),
                    candidate_path.read_bytes(),
                    f"{label}:{output}",
                    recorder,
                )
            else:
                try:
                    baseline_text = baseline_path.read_bytes().decode("utf-8")
                    candidate_text = candidate_path.read_bytes().decode("utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    raise ComparisonError(
                        f"{label}:{output}: numeric comparison requires UTF-8 text: {exc}"
                    ) from exc
                metrics[output] = compare_numeric_text(
                    baseline_text,
                    candidate_text,
                    f"{label}:{output}",
                    float(comparison["rtol"]),
                    float(comparison["atol"]),
                    recorder,
                    tensor_field_bounds(baseline_text, comparison),
                )
                metrics[output].update(comparison)
        except (ComparisonError, OSError) as exc:
            comparison_errors.append(str(exc))

    for mutable_path in case.get("mutable_inputs", []):
        try:
            metrics[f"mutable:{mutable_path}"] = compare_exact_bytes(
                (baseline_dir / mutable_path).read_bytes(),
                (candidate_dir / mutable_path).read_bytes(),
                f"{label}:mutable:{mutable_path}",
                recorder,
            )
        except (ComparisonError, OSError) as exc:
            comparison_errors.append(str(exc))

    for stream_name, normalize in (
        ("stdout", normalize_stdout),
        ("stderr", normalize_stderr),
    ):
        try:
            baseline_stream = normalize(
                read_stream(Path(baseline[f"{stream_name}_path"]))
            )
            candidate_stream = normalize(
                read_stream(Path(candidate[f"{stream_name}_path"]))
            )
            metrics[stream_name] = compare_exact_bytes(
                baseline_stream,
                candidate_stream,
                f"{label}:{stream_name}",
                recorder,
            )
        except (ComparisonError, OSError) as exc:
            comparison_errors.append(str(exc))

    if comparison_errors:
        raise ComparisonError("\n".join(comparison_errors))
    return metrics


def validate_run_result(result: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    role = result["role"]
    label = f"{case['id']}:{role}"
    if result["timed_out"]:
        raise ComparisonError(f"{label}: timed out")
    if result["unsafe_workdir_entries"]:
        raise ComparisonError(
            f"{label}: generated symlink or non-regular path: "
            f"{result['unsafe_workdir_entries']}"
        )
    if result["unauthorized_input_changes"]:
        raise ComparisonError(
            f"{label}: staged input changed without mutable_inputs authorization: "
            f"{result['unauthorized_input_changes']}"
        )

    if result["returncode"] != 0:
        raise ComparisonError(f"{label}: expected exit 0, got {result['returncode']}")
    workdir = Path(result["workdir"])
    normalized_streams = {
        "stdout_contains": normalize_stdout(read_stream(Path(result["stdout_path"]))),
        "stderr_contains": normalize_stderr(read_stream(Path(result["stderr_path"]))),
    }
    for field, stream in normalized_streams.items():
        expected_diagnostic = case.get(field)
        if expected_diagnostic is not None and expected_diagnostic.encode("utf-8") not in stream:
            raise ComparisonError(
                f"{label}: {field.removesuffix('_contains')} does not contain "
                f"expected diagnostic {expected_diagnostic!r}"
            )

    expected_outputs = sorted(case["outputs"])
    if result["generated_files"] != expected_outputs:
        missing = sorted(set(expected_outputs) - set(result["generated_files"]))
        unexpected = sorted(set(result["generated_files"]) - set(expected_outputs))
        raise ComparisonError(
            f"{label}: generated-file inventory differs from manifest; "
            f"missing={missing}, unexpected={unexpected}"
        )
    allow_empty_outputs = set(case.get("allow_empty_outputs", []))
    for output in result["generated_files"]:
        validate_generated_output(
            workdir / output,
            output,
            f"{label}:{output}",
            allow_empty=output in allow_empty_outputs,
        )


def execute_case(
    case: Mapping[str, Any],
    manifest: Mapping[str, Any],
    baseline: Path,
    candidate: Path,
    invocation_root: Path,
    repo_root: Path,
    device_environment: Mapping[str, str],
    timeout_scale: float,
    recorder: DifferenceRecorder,
) -> Dict[str, Any]:
    print(f"[{case['id']}] {case['description']}")
    runs: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    metrics: Dict[str, Any] = {}
    cross_version_compared = False
    for role, executable in (("baseline", baseline), ("candidate", candidate)):
        print(f"  run {role}", flush=True)
        result = run_once(
            executable,
            case,
            manifest,
            role,
            invocation_root,
            repo_root,
            device_environment,
            timeout_scale,
        )
        runs[role] = result
        try:
            validate_run_result(result, case)
        except ComparisonError as exc:
            errors.append(str(exc))

    if not errors:
        cross_version_compared = True
        try:
            metrics.update(compare_run_pair(runs["baseline"], runs["candidate"], case, recorder))
        except ComparisonError as exc:
            errors.append(str(exc))

    status = "PASS" if not errors else "FAIL"
    if status == "PASS":
        print("  PASS")
    else:
        print(f"  FAIL: {errors[0]}")
    return {
        "id": case["id"],
        "status": status,
        "errors": errors,
        "runs": runs,
        "not_run": {},
        "execution_contract": "two_sided",
        "cross_version_comparison_enabled": True,
        "cross_version_compared": cross_version_compared,
        "metrics": metrics,
        "workdirs_retained": True,
    }


def cleanup_case_workdirs(
    case_results: Sequence[MutableMapping[str, Any]],
    invocation_root: Path,
    keep_all: bool,
) -> None:
    retained_case_ids = {
        case_result["id"]
        for case_result in case_results
        if case_result["status"] != "PASS"
    }

    for case_result in case_results:
        retain = keep_all or case_result["id"] in retained_case_ids
        case_result["workdirs_retained"] = retain
        if not retain:
            case_root = invocation_root / "cases" / case_result["id"]
            if case_root.exists():
                shutil.rmtree(case_root)
            capture_root = invocation_root / "captures" / case_result["id"]
            if capture_root.exists():
                shutil.rmtree(capture_root)


def select_cases(
    manifest: Mapping[str, Any],
    suite: str,
    patterns: Sequence[str],
    program: Optional[str] = None,
) -> List[Mapping[str, Any]]:
    selected = [case for case in manifest["cases"] if suite in case["suites"]]
    if program is not None:
        selected = [case for case in selected if case.get("program", "gpumd") == program]
    if patterns:
        selected = [
            case
            for case in selected
            if any(fnmatch.fnmatchcase(case["id"], pattern) for pattern in patterns)
        ]
    if not selected:
        raise ConfigurationError("No cases selected")
    return selected


def write_report(report: Mapping[str, Any]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(
        report.get(
            "run_id", dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
    )
    report_path = REPORT_DIR / f"report-{stamp}.json"
    report_text = json.dumps(report, indent=2, sort_keys=False) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    temporary_latest = REPORT_DIR / f".latest-{stamp}.tmp"
    temporary_latest.write_text(report_text, encoding="utf-8")
    os.replace(temporary_latest, REPORT_DIR / "latest.json")
    return report_path


def main() -> int:
    try:
        manifest = read_manifest_data()
        args = parse_arguments(manifest)
        if not math.isfinite(args.timeout_scale) or args.timeout_scale <= 0:
            raise ConfigurationError("--timeout-scale must be positive")
        repo_root = Path(args.repo_root).resolve()
        if not repo_root.is_dir():
            raise ConfigurationError(f"Repository root does not exist: {repo_root}")
        validate_manifest(manifest, repo_root)
        selected = select_cases(manifest, args.suite, args.case, args.program)

        if args.check_manifest:
            print(
                f"Manifest OK: {len(manifest['cases'])} cases, "
                f"{len(available_suites(manifest))} suites"
            )
            return 0
        if args.list:
            for case in selected:
                print(f"{case['id']:<40} {case['description']}")
            print(f"{len(selected)} case(s)")
            return 0

        requested_programs = {
            case.get("program", "gpumd") for case in selected
        }
        program_arguments = {
            "gpumd": (
                args.baseline,
                args.candidate,
                "--baseline",
                "--candidate",
            ),
            "nep": (
                args.baseline_nep,
                args.candidate_nep,
                "--baseline-nep",
                "--candidate-nep",
            ),
        }
        executables: Dict[str, Dict[str, Path]] = {}
        for program in sorted(requested_programs):
            baseline_value, candidate_value, baseline_option, candidate_option = (
                program_arguments[program]
            )
            if baseline_value is None or candidate_value is None:
                raise ConfigurationError(
                    f"{baseline_option} and {candidate_option} are required "
                    f"for selected {program} cases"
                )
            baseline_path = resolve_command_path(baseline_value, repo_root)
            candidate_path = resolve_command_path(candidate_value, repo_root)
            for role, executable in (
                (f"{program} baseline", baseline_path),
                (f"{program} candidate", candidate_path),
            ):
                if not executable.is_file():
                    raise ConfigurationError(
                        f"{role} executable does not exist: {executable}"
                    )
                if not os.access(executable, os.X_OK):
                    raise ConfigurationError(
                        f"{role} executable is not executable: {executable}"
                    )
            executables[program] = {
                "baseline": baseline_path,
                "candidate": candidate_path,
            }

        if WORK_ROOT.exists():
            if WORK_ROOT.is_symlink():
                raise ConfigurationError(f"Work root must not be a symlink: {WORK_ROOT}")
            shutil.rmtree(WORK_ROOT)
        WORK_ROOT.mkdir(parents=True)

        run_id = (
            dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + f"-p{os.getpid()}"
        )
        invocation_root = (WORK_ROOT / run_id).resolve()
        require_inside(invocation_root, WORK_ROOT, "invocation work directory")
        invocation_root.mkdir(parents=True)
        device_environment = resolve_device_environment(args.device)
        report: MutableMapping[str, Any] = {
            "schema_version": 2,
            "started_utc": utc_now(),
            "suite": args.suite,
            "case_patterns": args.case,
            "requested_device": args.device,
            "device_environment": device_environment,
            "keep_all": args.keep_all,
            "run_id": run_id,
            "work_root": str(invocation_root),
            "repo_root": str(repo_root),
            "executables": {
                program: {
                    role: executable_metadata(path)
                    for role, path in pair.items()
                }
                for program, pair in executables.items()
            },
            "manifest_sha256": sha256_bytes(
                json.dumps(manifest, sort_keys=True).encode("utf-8")
            ),
            "manifest_files": {
                path.relative_to(PACKAGE_ROOT).as_posix(): sha256_file(path)
                for path in (
                    MANIFEST_PATH,
                    PACKAGE_ROOT / "gpumd" / "manifest.json",
                    PACKAGE_ROOT / "nep" / "manifest.json",
                )
            },
            "cases": [],
        }
        if "gpumd" in executables:
            report["baseline"] = executable_metadata(executables["gpumd"]["baseline"])
            report["candidate"] = executable_metadata(executables["gpumd"]["candidate"])
        if "nep" in executables:
            report["baseline_nep"] = executable_metadata(executables["nep"]["baseline"])
            report["candidate_nep"] = executable_metadata(executables["nep"]["candidate"])
        recorder = DifferenceRecorder(invocation_root)
        for case in selected:
            program = case.get("program", "gpumd")
            report["cases"].append(
                execute_case(
                    case,
                    manifest,
                    executables[program]["baseline"],
                    executables[program]["candidate"],
                    invocation_root,
                    repo_root,
                    device_environment,
                    args.timeout_scale,
                    recorder,
                )
            )
        cleanup_case_workdirs(report["cases"], invocation_root, args.keep_all)
        report["relations"] = []  # schema-v2 report compatibility only
        report["finished_utc"] = utc_now()
        failed = [case for case in report["cases"] if case["status"] != "PASS"]
        report["summary"] = {
            "passed": len(report["cases"]) - len(failed),
            "failed": len(failed),
            "total": len(report["cases"]),
            "relations_passed": 0,
            "relations_failed": 0,
            "relations_skipped": 0,
            "relations_total": 0,
        }
        report_path = write_report(report)
        if not failed and not args.keep_all:
            shutil.rmtree(invocation_root)
        print(
            f"Summary: {report['summary']['passed']} passed, "
            f"{report['summary']['failed']} failed; "
            f"report: {report_path.relative_to(PACKAGE_ROOT)}"
        )
        return 1 if failed else 0
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
