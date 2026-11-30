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
    nb = metadata["band_max"]
    expected_columns = (["#", "structure", "kpoint", "kx", "ky", "kz"] +
                        [f"nesk_{n}" for n in range(nb)] + [f"ref_{n}" for n in range(nb)])
    headers = [line.split() for line in path.read_text().splitlines()
               if line.lstrip().startswith("#")]
    check(len(headers) == 2 and headers[1] == expected_columns, "wrong band column labels")
    check(headers[0][:2] == ["#", "band_weights"] and len(headers[0]) == 2 + nb,
          "wrong band weight header")
    for n, (token, weight) in enumerate(zip(headers[0][2:], metadata["band_weights"])):
        index, actual = token.split(":")
        check(int(index) == n and float(actual) == weight, "wrong band weight")
    check(len(bands) == count and all(len(row) == 5 + 2*nb for row in bands), "incomplete band output")
    cursor = 0
    for sid, source in enumerate(metadata["structures"]):
        for kid, (kpoint, reference) in enumerate(zip(source["kpoints"], source["reference"])):
            row = bands[cursor]
            check(row[:2] == [sid, kid], "wrong structure/k-point index")
            for actual, expected in zip(row[2:5], kpoint):
                near(actual, expected, atol=2e-7, rtol=2e-6)
            for actual, expected in zip(row[5+nb:], reference):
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
    check([row[0] for row in losses] == [1, 2], "wrong epoch sequence")
    check(all(len(row) == 5 for row in losses), "wrong loss column count")
    bands = check_band_output(directory / "band_train.out", metadata)
    validate_model(directory / "nesk.txt", metadata)
    return check_weighted_bias(bands, metadata)


def read_model(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    check(rows and rows[0] == ["nesk", "2"], f"unexpected model identifier/version in {path}")
    i = next(i for i, row in enumerate(rows) if row[0] == "parameters")
    header = rows[:i]
    count = int(rows[i][1])
    check(count > 0, "empty parameter block")
    values = rows[i+1:i+1+count]
    check(len(values) == count and all(len(row) == 1 for row in values), "invalid parameter block")
    parameters = [float(row[0]) for row in values]
    i += 1 + count
    check(i < len(rows) and rows[i][0] == "q_scaler", "missing q_scaler block")
    count = int(rows[i][1])
    values = rows[i+1:]
    check(count > 0 and len(values) == count and all(len(row) == 1 for row in values), "invalid q_scaler block")
    scalers = [float(row[0]) for row in values]
    check(all(math.isfinite(x) for x in parameters + scalers), "non-finite model data")
    check(all(x > 0 for x in scalers), "nonpositive descriptor scale")
    return header, parameters, scalers


def validate_model(path, metadata):
    header, _, _ = read_model(path)
    fields = {row[0]: row[1:] for row in header}
    check("dispersion" not in fields, "obsolete model header field")
    check(fields["basis"] == [metadata["basis"]], "wrong model basis")
    check(fields["type"] == [str(len(metadata["elements"]))] + list(metadata["elements"]),
          "wrong model elements")
    check(fields["band_range"] == ["0", str(metadata["band_max"])], "wrong model band range")


def compare_outputs(old, new, atol=2e-5, rtol=2e-4, prediction=False):
    """Compare training or fixed-model prediction outputs.

    Prediction compares bands only. Training also compares the model and
    loss columns other than elapsed time. Model parameter counts and finiteness
    are checked, but their value differences are diagnostic only.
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
        check(len(ha) == len(hb), "model header size differs")
        for a, b in zip(ha, hb):
            tokens(a, b, "nesk.txt:header")
        check(len(pa) == len(pb), "nesk.txt:parameters size differs")
        maxima["nesk.txt:parameters"] = max(abs(a - b) for a, b in zip(pa, pb))
        sequence(qa, qb, "nesk.txt:q_scaler")

    check(not errors, "numerical regression:\n" + "\n".join(errors))
    return maxima
