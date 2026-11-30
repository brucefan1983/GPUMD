#!/usr/bin/env python3
"""Compare pre-change and post-change NeSK executables on identical real data."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from output_compare import (
    BIAS_ATOL, check, check_band_output, check_training_outputs, check_weighted_bias,
    compare_outputs, near, numbers, read_model,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
DATASETS = {"diamond": (("C",), 32), "graphene": (("C",), 72),
            "silicon": (("Si",), 28), "sige": (("Si", "Ge"), 28)}
BASES = ("sp3", "sp3sstar", "sp3d5", "sp3d5sstar")
ORBITALS = dict(zip(BASES, (4, 5, 9, 10)))


def binary_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_input(directory, name, basis, k_batch=32, *, prediction=False, automatic=False,
                  with_reference=True, band_range=None):
    directory.mkdir(parents=True, exist_ok=False)
    elements, band_max = DATASETS[name]
    frames = []
    # Read fixture data independently of the executable.
    with (FIXTURES / (name + ".xyz")).open() as stream:
        for line in stream:
            count = int(line)
            fields = dict(token.split("=", 1) for token in shlex.split(next(stream)))
            nk, nb = int(fields["nkpoints"]), int(fields["nbands"])
            ks, es = [list(map(float, fields[key].split())) for key in ("kpoints", "bands")]
            atoms = [next(stream) for _ in range(count)]
            check(len(ks) == 3*nk and len(es) == nb*nk and nb >= band_max, "invalid fixture bands")
            frames.append((count, fields, atoms, nk, nb, ks, es))
    band_min = 0
    if automatic:
        band_max = min(min(count * ORBITALS[basis], nb) if with_reference else
                       count * ORBITALS[basis] for count, _, _, _, nb, _, _ in frames)
    elif band_range is not None:
        band_min, band_max = band_range
    weights = ([1.0] * (band_max - band_min) if prediction else
               [0.5 if n < 2 else 1.5 for n in range(band_min, band_max)])
    metadata = {"elements": elements, "band_min": band_min, "band_max": band_max,
                "basis": basis, "structures": [], "band_weights": weights,
                "has_reference": with_reference}
    for count, fields, atoms, nk, nb, ks, es in frames:
        check(band_max - band_min <= count * ORBITALS[basis], "invalid model band range")
        check(not with_reference or band_max <= nb, "invalid reference band range")
        metadata["structures"].append({
            "kpoints": [ks[3*i:3*i+3] for i in range(nk)],
            "reference": [es[nb*i+band_min:nb*i+band_max] for i in range(nk)] if with_reference else []})
    xyz = directory / "train.xyz"
    if with_reference:
        shutil.copyfile(FIXTURES / (name + ".xyz"), xyz)
    else:
        with xyz.open("w") as stream:
            for count, fields, atoms, _, _, _, _ in frames:
                fields = {key: value for key, value in fields.items() if key not in ("nbands", "bands")}
                stream.write(str(count) + "\n")
                stream.write(" ".join(f'{key}="{value}"' for key, value in fields.items()) + "\n")
                stream.writelines(atoms)
    if prediction:
        control = "prediction 1\n"
    else:
        metadata["epochs"] = 4
        control = f"""type {len(elements)} {' '.join(elements)}
basis {basis}
cutoff 3.2 3.2 3.2
n_max 1 1
basis_size 2 2
l_max 2
neuron 4 4
epoch {metadata['epochs']}
seed 17
batch 1 {k_batch}
learning_rate 0.003
lr_scheduler plateau 0.5 20 3.0e-4 1.0e-6
"""
    if not automatic:
        control += f"band_range {band_min} {band_max}\n"
        if not prediction and band_min < min(2, band_max):
            control += f"band_weight {band_min} {min(2, band_max)} 0.5\n"
        if not prediction and max(2, band_min) < band_max:
            control += f"band_weight {max(2, band_min)} {band_max} 1.5\n"
    (directory / "nesk.in").write_text(control)
    return metadata


def run_executable(executable, directory, timeout, expected_error=None):
    log = directory / "run.log"
    try:
        result = subprocess.run([str(executable)], cwd=directory, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        log.write_text(output.decode(errors="replace") if isinstance(output, bytes) else output)
        raise AssertionError(f"timeout ({timeout}s); see {log}") from exc
    log.write_text("$ " + shlex.quote(str(executable)) + "\n" + result.stdout)
    if expected_error is None:
        check(result.returncode == 0, f"exit {result.returncode}; see {log}\n{result.stdout[-2500:]}")
    else:
        check(result.returncode != 0 and expected_error in result.stdout,
              f"expected failure {expected_error!r}; see {log}")


def check_run_files(directory, training):
    expected = {"nesk.in", "train.xyz", "nesk.txt", "band_train.out", "run.log"}
    if training:
        expected.add("loss.out")
    actual = {path.name for path in directory.iterdir()}
    check(actual == expected,
          f"unexpected file set: missing={sorted(expected - actual)}, "
          f"extra={sorted(actual - expected)}")


def training_band_range(name, k_batch):
    return (0, DATASETS[name][1] if k_batch == 1 else 3)


def run_training(executable, directory, name, basis, k_batch, timeout):
    metadata = prepare_input(directory, name, basis, k_batch,
                             band_range=training_band_range(name, k_batch))
    run_executable(executable, directory, timeout)
    bias = check_training_outputs(directory, metadata)
    check_run_files(directory, training=True)
    return bias, metadata


def run_prediction(executable, directory, name, basis, model, model_hash, timeout,
                   *, automatic=False, with_reference=True, band_range=None, bias_metadata=None):
    metadata = prepare_input(directory, name, basis, prediction=True, automatic=automatic,
                             with_reference=with_reference, band_range=band_range)
    copied_model = directory / "nesk.txt"
    shutil.copyfile(model, copied_model)
    check(binary_hash(copied_model) == model_hash, "prediction model differs from source")
    run_executable(executable, directory, timeout)
    check(binary_hash(copied_model) == model_hash, "prediction changed the model file")
    check_run_files(directory, training=False)
    bands = check_band_output(directory / "band_train.out", metadata)
    return check_weighted_bias(bands, bias_metadata) if bias_metadata is not None else metadata


def compare_common_bands(baseline, candidate, count, atol, rtol, shift=0.0):
    a, b = numbers(baseline / "band_train.out"), numbers(candidate / "band_train.out")
    check(len(a) == len(b), "prediction row count changed")
    for x, y in zip(a, b):
        check(x[:5] == y[:5], "prediction structure/k-point coordinates changed")
        for u, v in zip(x[5:5+count], y[5:5+count]):
            if shift:
                near(v - u, shift, atol=BIAS_ATOL, rtol=0)
            else:
                near(v, u, atol=atol, rtol=rtol)


def check_prediction_controls(executable, directory, basis, model, model_hash, timeout, atol, rtol):
    # The normal fixed-model prediction is in directory/predict.
    baseline = directory / "predict"
    nb = DATASETS["sige"][1]
    variants = (
        ("automatic", True, True, None),
        ("no_reference", True, False, None),
        ("subset", False, True, (2, nb)),
    )
    for label, auto, refs, interval in variants:
        target = directory / label
        metadata = run_prediction(executable, target, "sige", basis, model, model_hash,
                                  timeout, automatic=auto, with_reference=refs, band_range=interval)
        count = min(nb, metadata["band_max"] - metadata["band_min"])
        compare_common_bands(baseline, target, count, atol, rtol)

    # Reorder named records and blocks, add comments, and vary only the model's energy zero.
    fields, parameters, scalers = read_model(model)
    shift = 0.25
    shifted = directory / "shifted_model.txt"
    lines = ["nesk " + " ".join(fields["nesk"]), "# Reordered model records",
             f"@ Q_SCALER {len(scalers)}", " ".join(map(repr, scalers))]
    for key in reversed(list(fields)):
        if key == "nesk":
            continue
        values = [repr(float(fields[key][0]) + shift)] if key == "energy_shift" else fields[key]
        lines.append(key + " " + " ".join(values) + " # field")
    lines += [f"@ parameters {len(parameters)}", " ".join(map(repr, parameters))]
    shifted.write_text("\n".join(lines) + "\n")
    target = directory / "shifted"
    run_prediction(executable, target, "sige", basis, shifted, binary_hash(shifted), timeout)
    compare_common_bands(baseline, target, nb, atol, rtol, shift=shift)


def check_invalid_models(executable, directory, basis, model, timeout):
    text = model.read_text()
    lines = text.splitlines(keepends=True)
    parameter_index = next(i for i, line in enumerate(lines) if line.startswith("@ parameters "))
    parameter_count = int(lines[parameter_index].split()[2])
    scaler_index = next(i for i, line in enumerate(lines) if line.startswith("@ q_scaler "))
    # Remove one value and decrement the declared count, so the block is syntactically complete.
    truncated = (lines[:parameter_index] + [f"@ parameters {parameter_count - 1}\n"] +
                 lines[parameter_index+2:])
    invalid = {
        "missing_field": ("".join(line for line in lines if not line.startswith("energy_shift ")),
                          "Missing model field"),
        "wrong_count": ("".join(truncated), "parameter count does not match"),
        "bad_scaler": ("".join(lines[:scaler_index+1] + ["0\n"] + lines[scaler_index+2:]),
                       "q_scaler values must be positive"),
        "wrong_version": (text.replace("format_version 1", "format_version 2", 1),
                          "Unsupported NeSK format_version"),
        "duplicate_field": (text + "basis sp3\n", "Unknown or duplicate model field"),
        "unknown_block": (text + "@ unsupported 1\n0\n", "Unknown or duplicate model block"),
    }
    for label, (content, error) in invalid.items():
        target = directory / label
        prepare_input(target, "sige", basis, prediction=True)
        (target / "nesk.txt").write_text(content)
        run_executable(executable, target, timeout, expected_error=error)
    for keyword in ("basis sp3", "batch 1 32", "band_weight 0 1 1"):
        name = keyword.split()[0]
        target = directory / (name + "_in_input")
        prepare_input(target, "sige", basis, prediction=True)
        shutil.copyfile(model, target / "nesk.txt")
        with (target / "nesk.in").open("a") as stream:
            stream.write(keyword + "\n")
        run_executable(executable, target, timeout,
                       expected_error=f"Keyword '{name}' is not used in prediction mode.")


def main():
    parser = argparse.ArgumentParser(description="Compare old/new NeSK binaries")
    parser.add_argument("--old", required=True, type=Path, help="executable before the change")
    parser.add_argument("--new", required=True, type=Path, help="executable after the change")
    parser.add_argument("--dataset", action="append", choices=tuple(DATASETS),
                        help="select training data; sige also selects fixed-model prediction")
    parser.add_argument("--basis", action="append", choices=BASES,
                        help="select bases for training and fixed-model prediction")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per process")
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-4)
    parser.add_argument("--workdir", type=Path, help="new directory, always retained")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0 or not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("timeout must be positive; tolerances must be finite and nonnegative")
    binaries = {"old": args.old.resolve(), "new": args.new.resolve()}
    for name, path in binaries.items():
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"{name} executable is missing or not executable: {path}")
    datasets = list(dict.fromkeys(args.dataset or DATASETS))
    bases = list(dict.fromkeys(args.basis or BASES))
    for name in datasets:
        path = FIXTURES / (name + ".xyz")
        if not path.is_file():
            parser.error(f"fixture missing: {path}")
    work = args.workdir.resolve() if args.workdir else Path(tempfile.mkdtemp(prefix="nesk-exe-tests-"))
    if args.workdir:
        work.mkdir(parents=True, exist_ok=False)
    print(f"Work directory: {work}", flush=True)
    report = {"mode": "old_new", "atol": args.atol, "rtol": args.rtol, "bias_atol_eV": BIAS_ATOL,
              "executables": {name: {"path": str(path), "sha256": binary_hash(path)}
                              for name, path in binaries.items()}, "cases": []}
    prediction_models = {}
    invalid_models_checked = False

    def record_result(record):
        report["cases"].append(record)
        detail = ": " + record["error"] if "error" in record else ""
        print(f"{record['status']} {record['name']}{detail}", flush=True)
        (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    for name in datasets:
        for basis in bases:
            for k_batch in (1, 3):
                label = f"train_{name}_{basis}_kbatch_{k_batch}"
                record = {"name": label}
                try:
                    outputs = {}
                    record["weighted_train_bias_eV"] = {}
                    record["weighted_reload_bias_eV"] = {}
                    record["reload_max_abs_difference"] = {}
                    for version, executable in binaries.items():
                        directory = work / label / version / "train"
                        bias, training_metadata = run_training(
                            executable, directory, name, basis, k_batch, args.timeout)
                        record["weighted_train_bias_eV"][version] = bias
                        outputs[version] = directory
                        model = directory / "nesk.txt"
                        model_hash = binary_hash(model)
                        reload_dir = directory.parent / "reload"
                        record["weighted_reload_bias_eV"][version] = run_prediction(
                            executable, reload_dir, name, basis, model, model_hash, args.timeout,
                            band_range=training_band_range(name, k_batch),
                            bias_metadata=training_metadata)
                        record["reload_max_abs_difference"][version] = compare_outputs(
                            directory, reload_dir, args.atol, args.rtol, prediction=True)
                        if name == "sige" and k_batch == 1 and version == "old":
                            prediction_models[basis] = (model, model_hash, training_metadata)
                    record["max_abs_difference"] = compare_outputs(
                        outputs["old"], outputs["new"], args.atol, args.rtol)
                    record["status"] = "PASS"
                except Exception as exc:
                    record.update(status="FAIL", error=str(exc))
                record_result(record)

    if "sige" in datasets:
        for basis in bases:
            label = f"predict_sige_{basis}"
            training_case = f"train_sige_{basis}_kbatch_1"
            record = {"name": label, "training_case": training_case}
            if basis not in prediction_models:
                record.update(status="SKIP", error=f"baseline training failed: {training_case}")
            else:
                model, model_hash, training_metadata = prediction_models[basis]
                record.update(model_source=str(model), model_sha256=model_hash)
                try:
                    outputs = {}
                    for version, executable in binaries.items():
                        directory = work / label / version / "predict"
                        run_prediction(executable, directory, "sige", basis, model, model_hash,
                                       args.timeout, bias_metadata=training_metadata)
                        outputs[version] = directory
                        check_prediction_controls(executable, directory.parent, basis, model, model_hash,
                                                  args.timeout, args.atol, args.rtol)
                    if not invalid_models_checked:
                        check_invalid_models(binaries["new"], work / label / "invalid_models",
                                             basis, model, args.timeout)
                        invalid_models_checked = True
                    record["max_abs_difference"] = compare_outputs(
                        outputs["old"], outputs["new"], args.atol, args.rtol, prediction=True)
                    record["status"] = "PASS"
                except Exception as exc:
                    record.update(status="FAIL", error=str(exc))
            record_result(record)

    passed = sum(c["status"] == "PASS" for c in report["cases"])
    failed = sum(c["status"] == "FAIL" for c in report["cases"])
    skipped = sum(c["status"] == "SKIP" for c in report["cases"])
    report["summary"] = {"passed": passed, "failed": failed, "skipped": skipped}
    (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped", flush=True)
    if failed or skipped or args.keep or args.workdir:
        print(f"Inputs, logs and summary.json retained in: {work}", flush=True)
    else:
        shutil.rmtree(work)
    return int(failed > 0 or skipped > 0)


if __name__ == "__main__":
    raise SystemExit(main())
