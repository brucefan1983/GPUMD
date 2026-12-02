"""Compare machine-readable NeSK outputs; never inspect terminal messages."""

import math
import re


BIAS_ATOL = 2e-5  # eV; allow roundoff in the final uniform energy shift.


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def near(a, b, atol=2e-5, rtol=2e-4):
    check(math.isfinite(a) and math.isfinite(b), "non-finite comparison")
    check(abs(a - b) <= atol + rtol * abs(b), f"{a:.10g} != {b:.10g}")


def numbers(path):
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    check(rows and all(math.isfinite(x) for row in rows for x in row), f"invalid numbers in {path}")
    return rows


def check_band_output(path, metadata):
    bands = numbers(path)
    count = sum(len(s["kpoints"]) for s in metadata["structures"])
    band_min, band_max = metadata["band_min"], metadata["band_max"]
    nb = band_max - band_min
    refs = metadata["has_reference"]
    expected_columns = (["#", "structure", "kpoint", "kx", "ky", "kz"] +
                        [f"nesk_{n}" for n in range(nb)] +
                        ([f"ref_{n}" for n in range(band_min, band_max)] if refs else []))
    headers = [line.split() for line in path.read_text().splitlines()
               if line.lstrip().startswith("#")]
    check(len(headers) == 2 and headers[1] == expected_columns, "wrong band column labels")
    check(headers[0][:2] == ["#", "band_weights"] and len(headers[0]) == 2 + nb,
          "wrong band weight header")
    for n, (token, weight) in enumerate(zip(headers[0][2:], metadata["band_weights"])):
        index, actual = token.split(":")
        check(int(index) == band_min + n and float(actual) == weight, "wrong band weight")
    check(len(bands) == count and all(len(row) == 5 + nb*(2 if refs else 1) for row in bands),
          "incomplete band output")
    cursor = 0
    for sid, source in enumerate(metadata["structures"]):
        for kid, kpoint in enumerate(source["kpoints"]):
            row = bands[cursor]
            check(row[:2] == [sid, kid], "wrong structure/k-point index")
            for actual, expected in zip(row[2:5], kpoint):
                near(actual, expected, atol=2e-7, rtol=2e-6)
            if refs:
                for actual, expected in zip(row[5+nb:], source["reference"][kid]):
                    near(actual, expected, atol=2e-6, rtol=2e-6)
            cursor += 1
    return bands


def check_weighted_bias(bands, metadata):
    """Check the structure-balanced weighted bias against the input references."""
    weights = metadata["band_weights"]
    weight_sum = math.fsum(weights)
    cursor = 0
    biases = []
    for source in metadata["structures"]:
        references = source["reference"]
        nk = len(references)
        error = math.fsum(
            w * (bands[cursor + k][5 + n] - reference[n])
            for k, reference in enumerate(references) for n, w in enumerate(weights))
        biases.append(error / (nk * weight_sum))
        cursor += nk
    bias = math.fsum(biases) / len(biases)
    check(abs(bias) <= BIAS_ATOL, f"final weighted bias {bias:.9g} eV exceeds {BIAS_ATOL:g} eV")
    return bias


def check_training_outputs(directory, metadata):
    path = directory / "loss.out"
    losses = numbers(path)
    expected = "# epoch learning_rate mean_abs_parameter band_rmse_train_batch epoch_seconds"
    check(path.read_text().splitlines()[0].split() == expected.split(), "wrong loss header")
    check([row[0] for row in losses] == list(range(1, metadata["epochs"] + 1)),
          "wrong epoch sequence")
    check(all(len(row) == 5 for row in losses), "wrong loss column count")
    bands = check_band_output(directory / "band_train.out", metadata)
    validate_model(directory / "nesk.txt", metadata)
    return check_weighted_bias(bands, metadata)


def read_model(path):
    rows = [line.split("#", 1)[0].split() for line in path.read_text().splitlines()]
    check(rows and rows[0] and rows[0][0] == "nesk", f"wrong model identifier in {path}")
    rows = [row for row in rows if row]
    fields = {"nesk": rows[0][1:]}
    check(len(fields["nesk"]) >= 2 and int(fields["nesk"][0]) == len(fields["nesk"]) - 1,
          "wrong model element count")
    blocks = {}
    i = 1
    while i < len(rows):
        row = rows[i]
        i += 1
        if row[0] == "@":
            check(len(row) == 3, "invalid model block marker")
            name, count = row[1].lower(), int(row[2])
            check(name not in blocks and count > 0, "invalid or duplicate model block")
            values = []
            while len(values) < count and i < len(rows):
                values.extend(map(float, rows[i]))
                i += 1
            check(len(values) == count, "invalid model block size")
            blocks[name] = values
        else:
            name = row[0].lower()
            check(name not in fields, "duplicate model field")
            fields[name] = row[1:]
    check(set(fields) == {"nesk", "format_version", "basis", "cutoff", "n_max", "basis_size",
                          "l_max", "neuron", "energy_shift"}, "wrong model fields")
    check(fields["format_version"] == ["1"], "wrong model version")
    check(len(fields["energy_shift"]) == 1 and math.isfinite(float(fields["energy_shift"][0])),
          "invalid energy shift")
    check(set(blocks) == {"parameters", "q_scaler"}, "wrong model blocks")
    parameters, scalers = blocks["parameters"], blocks["q_scaler"]
    check(all(math.isfinite(x) for x in parameters + scalers), "non-finite model data")
    check(all(x > 0 for x in scalers), "nonpositive descriptor scale")
    return fields, parameters, scalers


def validate_model(path, metadata):
    fields, parameters, scalers = read_model(path)
    check(fields["basis"] == [metadata["basis"]], "wrong model basis")
    check(fields["nesk"] == [str(len(metadata["elements"]))] + list(metadata["elements"]),
          "wrong model elements")
    check(list(map(float, fields["cutoff"])) == [3.2, 3.2, 3.2], "wrong model cutoffs")
    for field, expected in (("n_max", [1, 1]), ("basis_size", [2, 2]), ("l_max", [2]), ("neuron", [4, 4])):
        check(list(map(int, fields[field])) == expected, "wrong model " + field)
    # Independent parameter-count formula for the fixed regression architecture.
    onsite, homo, hetero = {"sp3": (2, 4, 5), "sp3sstar": (3, 7, 10),
                            "sp3d5": (3, 10, 14), "sp3d5sstar": (4, 14, 21)}[metadata["basis"]]
    t = len(metadata["elements"])
    dr, d, h = 2, 6, 4
    expected = (t * (h*d + h + onsite*h + onsite) +
                t * (h*d + h + dr*h + dr + homo*(dr+1)) +
                t*(t-1)//2 * (h*d + h + dr*h + dr + hetero*(dr+1)) + t*t*12)
    check(len(parameters) == expected and len(scalers) == d, "wrong model block counts")


def compare_outputs(old, new, atol=2e-5, rtol=2e-4, prediction=False):
    """Compare training or fixed-model prediction outputs.

    Prediction compares bands only. Training also compares the model and
    loss columns other than elapsed time. Model parameter counts and finiteness
    are checked, but parameter and energy-shift differences are diagnostic only.
    Indices/counts and model metadata must agree exactly. Other numerical
    comparisons use |new-old| <= atol + rtol*|old|. Whitespace and decimal
    formatting do not matter. Return maximum differences.
    """
    errors, maxima = [], {}

    def value(a, b, label):
        check(math.isfinite(a) and math.isfinite(b), "non-finite " + label)
        difference = abs(a-b)
        filename = label.split(":", 1)[0]
        maxima[filename] = max(maxima.get(filename, 0.0), difference)
        if difference > atol + rtol*abs(a) and len(errors) < 12:
            errors.append(f"{label}: old={a:.10g}, new={b:.10g}, abs_diff={difference:.3g}")

    def sequence(a, b, label):
        check(len(a) == len(b), label + " size differs")
        for i, (x, y) in enumerate(zip(a, b)):
            value(x, y, f"{label}[{i}]")

    def tokens(a, b, label):
        check(len(a) == len(b), label + " token count differs")
        for i, (x, y) in enumerate(zip(a, b)):
            if re.fullmatch(r"[+-]?\d+", x) and re.fullmatch(r"[+-]?\d+", y):
                check(int(x) == int(y), label + " integer differs")
                continue
            try:
                u, v = float(x), float(y)
            except ValueError:
                check(x == y, label + " metadata differs")
            else:
                check(u == v and math.isfinite(u), label + " numeric metadata differs")

    filenames = ("band_train.out",) if prediction else ("loss.out", "band_train.out")
    for filename in filenames:
        a, b = numbers(old / filename), numbers(new / filename)
        check(len(a) == len(b), filename + " row count differs")
        for i, (x, y) in enumerate(zip(a, b)):
            check(len(x) == len(y), filename + " column count differs")
            indices = 1 if filename == "loss.out" else 2
            check(x[:indices] == y[:indices], filename + " indices differ")
            # loss.out: epoch, lr, mean-|parameter|, band, time.
            sequence(x[indices:-1] if filename == "loss.out" else x[indices:],
                     y[indices:-1] if filename == "loss.out" else y[indices:], f"{filename}:row{i}")

    if not prediction:
        ha, pa, qa = read_model(old / "nesk.txt")
        hb, pb, qb = read_model(new / "nesk.txt")
        check(set(ha) == set(hb), "model fields differ")
        for key in ha:
            if key != "energy_shift":
                tokens(ha[key], hb[key], "nesk.txt:header")
        maxima["nesk.txt:energy_shift"] = abs(float(ha["energy_shift"][0]) - float(hb["energy_shift"][0]))
        check(len(pa) == len(pb), "nesk.txt:parameters size differs")
        maxima["nesk.txt:parameters"] = max(abs(a - b) for a, b in zip(pa, pb))
        sequence(qa, qb, "nesk.txt:q_scaler")

    check(not errors, "numerical regression:\n" + "\n".join(errors))
    return maxima
