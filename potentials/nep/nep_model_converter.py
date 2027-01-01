#!/usr/bin/env python3

"""Convert legacy NEP3/NEP4 models to format version 1, or export a version-1 model to NEP4."""

import argparse
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile


MODELS = {
    "": ("nep", 0, 0, 1, 1),
    "_temperature": ("nep_temperature", 1, 0, 1, 1),
    "_charge1": ("qnep1", 0, 1, 2, 1),
    "_charge2": ("qnep2", 0, 1, 2, 1),
    "_charge3": ("qnep3", 0, 1, 2, 1),
    "_dipole": ("nep_dipole", 0, 0, 1, 1),
    "_polarizability": ("nep_polarizability", 0, 0, 1, 2),
    "_vdw": ("nep_vdw", 0, 1, 1, 1),
    "_charge_vdw": ("qnep3_vdw", 0, 2, 2, 1),
}
ELEMENTS = {
    element.lower(): element for element in (
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
        "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
        "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
        "Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu"
    ).split()
}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
FLOAT_MAX = float.fromhex("0x1.fffffep+127")
MAX_NEURONS = 300


def records(stream, require_header=False):
    for line_number, line in enumerate(stream, 1):
        text = line.partition("#")[0].rstrip("\r\n")
        if any((ord(c) < 32 and c != "\t") or ord(c) >= 127 for c in text):
            raise ValueError(f"{stream.name}:{line_number}: invalid character")
        tokens = text.split()
        if require_header and line_number == 1 and not tokens:
            raise ValueError(f"{stream.name}: expected a model header on the first line")
        if tokens:
            yield f"{stream.name}:{line_number}", tokens


def next_record(source, filename):
    try:
        return next(source)
    except StopIteration:
        raise ValueError(f"{filename}: incomplete model header") from None


def read_field(source, filename, name, minimum, maximum):
    if isinstance(source, dict):
        if name not in source:
            raise ValueError(f"{filename}: missing field '{name}'")
        where, tokens = source.pop(name)
    else:
        where, tokens = next_record(source, filename)
    if tokens[0].lower() != name or not minimum <= len(tokens) - 1 <= maximum:
        raise ValueError(f"{where}: malformed {name} line")
    return f"{where}: {name}", tokens[1:]


def integer(token, minimum, maximum, where):
    if not re.fullmatch(r"[0-9]+", token):
        raise ValueError(f"{where}: invalid integer '{token}'")
    value = int(token)
    if not minimum <= value <= maximum:
        raise ValueError(f"{where}: integer must be in [{minimum}, {maximum}]")
    return value


def double_value(token, where):
    if not NUMBER.fullmatch(token):
        raise ValueError(f"{where}: invalid number '{token}'")
    value = float(token)
    nonzero = any(c in "123456789" for c in re.split("[eE]", token)[0])
    if not math.isfinite(value) or (value == 0.0 and nonzero):
        raise ValueError(f"{where}: number outside the double range: '{token}'")
    return value


def float_value(token, where):
    value = double_value(token, where)
    if abs(value) > FLOAT_MAX:
        raise ValueError(f"{where}: number outside the float range: '{token}'")
    rounded = struct.unpack("f", struct.pack("f", value))[0]
    if rounded == 0.0 and value != 0.0:
        raise ValueError(f"{where}: number underflows float: '{token}'")
    return rounded


def read_version_one(source, filename):
    fields = {}
    blocks = {}
    for where, tokens in source:
        block = tokens[0] == "@"
        if block and len(tokens) != 3:
            raise ValueError(f"{where}: expected @ <name> <count>")
        name = tokens[1 if block else 0].lower()
        if name in fields or name in blocks:
            raise ValueError(f"{where}: duplicate record '{name}'")
        if not block:
            fields[name] = where, tokens
            continue
        if name not in ("parameters", "q_scaler", "zbl_parameters"):
            raise ValueError(f"{where}: unsupported block '{name}'")
        count = integer(tokens[2], 1, sys.maxsize, where)
        values = []
        while len(values) < count:
            line, row = next(source, (None, None))
            if line is None:
                raise ValueError(f"{where}: truncated block '{name}'")
            if len(values) + len(row) > count:
                raise ValueError(f"{line}: too many values in '{name}'")
            for token in row:
                float_value(token, line)
            values.extend(row)
        blocks[name] = values

    where, version = read_field(fields, filename, "format_version", 1, 1)
    if version != ["1"]:
        raise ValueError(f"{where}: expected format_version 1")
    where, values = read_field(fields, filename, "model", 1, 1)
    name = values[0].lower()
    suffixes = {layout[0]: suffix for suffix, layout in MODELS.items()}
    if name not in suffixes:
        raise ValueError(f"{where}: no NEP4 equivalent for '{name}'")
    if "smooth_cutoff" in fields:
        where, values = read_field(fields, filename, "smooth_cutoff", 1, 1)
        if integer(values[0], 1, 4, where) != 1:
            raise ValueError(f"{where}: legacy NEP4 requires smooth_cutoff 1")
    tag = "nep4" + ("_zbl" if "zbl" in fields else "") + suffixes[name]
    return tag, fields, blocks


def read_legacy_data(source, filename, parameters, dim, zbl_count):
    expected = parameters + dim + zbl_count
    data = []
    for where, tokens in source:
        if len(tokens) != 1:
            raise ValueError(f"{where}: expected one numeric value per legacy model data line")
        if len(data) == expected:
            raise ValueError(f"{where}: unexpected data after {expected} model values")
        float_value(tokens[0], where)
        data.append(tokens[0])
    if len(data) != expected:
        raise ValueError(
            f"{filename}: expected {expected} values ({parameters} parameters, "
            f"{dim} scalers, {zbl_count} ZBL parameters), found {len(data)}"
        )
    return data


def read_model(filename, reverse=False):
    with filename.open(encoding="utf-8" if reverse else "utf-8-sig") as stream:
        source = records(stream, require_header=reverse)
        where, header = next_record(source, filename)
        tag = header[0].lower()
        if reverse:
            if tag != "nep":
                raise ValueError(f"{filename}: --reverse expects a 'nep' header on the first line")
            tag, source, blocks = read_version_one(source, filename)
        elif tag == "nep":
            version = next(
                (tokens[1:] for _, tokens in source if tokens[0].lower() == "format_version"), []
            )
            if version == ["1"]:
                raise ValueError(f"{where}: input already declares format_version 1; use --reverse for NEP4")
            raise ValueError(f"{where}: unsupported or missing format_version")
        is_nep3 = tag in ("nep3", "nep3_zbl")
        if not is_nep3 and not tag.startswith("nep4"):
            raise ValueError(
                f"{where}: expected nep3, nep3_zbl or a supported legacy NEP4 model, "
                f"found '{header[0]}'"
            )
        suffix = tag[4:]
        has_zbl = suffix.startswith("_zbl")
        if has_zbl:
            suffix = suffix[4:]
        if suffix not in MODELS:
            raise ValueError(f"{where}: unsupported model '{header[0]}'")
        name, extra_inputs, extra_outputs, globals_count, ann_count = MODELS[suffix]
        tensor = name in ("nep_dipole", "nep_polarizability")
        if has_zbl and tensor:
            raise ValueError(f"{where}: ZBL is not supported for {name}")
        if len(header) < 3:
            raise ValueError(f"{where}: missing element count or element list")
        num_types = integer(header[1], 1, len(ELEMENTS), where)
        if len(header) != num_types + 2:
            raise ValueError(f"{where}: expected {num_types} element symbols")
        elements = []
        for token in header[2:]:
            element = ELEMENTS.get(token.lower())
            if element is None or element in elements:
                raise ValueError(f"{where}: unknown or duplicate element '{token}'")
            elements.append(element)

        fields = []
        flexible_zbl = False
        if has_zbl:
            where, values = read_field(source, filename, "zbl", 2, 3)
            inner, outer = [float_value(v, where) for v in values[:2]]
            flexible_zbl = inner == 0.0 and outer == 0.0
            if flexible_zbl:
                if name != "nep":
                    raise ValueError(f"{where}: flexible ZBL is only supported for model nep")
                if len(values) != 2:
                    raise ValueError(f"{where}: flexible ZBL cannot have a cutoff factor")
            else:
                if inner < 0.0 or outer <= inner:
                    raise ValueError(f"{where}: ZBL requires 0 <= inner < outer")
                if len(values) == 3 and float_value(values[2], where) < 0.5:
                    raise ValueError(f"{where}: ZBL cutoff factor must be at least 0.5")
            fields.append(("zbl", values))

        where, values = read_field(source, filename, "cutoff", 4, 2 * num_types + 2)
        if len(values) not in (4, 2 * num_types + 2):
            raise ValueError(f"{where}: expected two cutoffs or one pair per element")
        if name in ("qnep1", "qnep2", "qnep3") and len(values) != 4:
            raise ValueError(f"{where}: {name} supports only uniform cutoffs")
        for index in range(0, len(values) - 2, 2):
            radial, angular = [float_value(v, where) for v in values[index:index + 2]]
            if not 3.0 <= angular <= radial <= 100.0:
                raise ValueError(f"{where}: cutoffs require 3 <= angular <= radial <= 100")
        for token in values[-2:]:
            integer(token, 0, 2147483647, where)
        fields.append(("cutoff", values))

        where, values = read_field(source, filename, "n_max", 2, 2)
        nr = integer(values[0], 0, 15, where)
        na = integer(values[1], 0, 14, where)
        fields.append(("n_max", values))
        where, values = read_field(source, filename, "basis_size", 2, 2)
        br = integer(values[0], 0, 16, where)
        ba = integer(values[1], 0, 16, where)
        fields.append(("basis_size", values))
        where, values = read_field(source, filename, "l_max", 3, 7)
        l_max = integer(values[0], 2, 8, where)
        flags = [integer(v, 0, 2 if i == 0 else 1, where) for i, v in enumerate(values[1:])]
        if flags[0] == 1:
            if not is_nep3:
                raise ValueError(f"{where}: q_222 must be 0 or 2")
            flags[0] = 2
            values[1] = "2"
        angular_dim = (na + 1) * (l_max + sum(v != 0 for v in flags))
        dim = nr + 1 + angular_dim + extra_inputs
        if angular_dim > 135 or dim > 150:
            raise ValueError(f"{where}: descriptor dimension exceeds the supported limit")
        fields.append(("l_max", values))
        where, ann = read_field(source, filename, "ann", 2, 2)
        n1 = integer(ann[0], 1, MAX_NEURONS, where)
        integer(ann[1], 0, 0, f"{where}: reserved field")
        fields.append(("ann", ann))

        ann_size = (dim + 2 + extra_outputs) * n1
        ann_types = 1 if is_nep3 else num_types
        parameters = (ann_types * ann_size + globals_count) * ann_count
        parameters += num_types**2 * ((nr + 1) * (br + 1) + (na + 1) * (ba + 1))
        zbl_count = 5 * num_types * (num_types + 1) if flexible_zbl else 0
        expected = parameters + dim + zbl_count
        references = []
        if reverse:
            if not tensor:
                where, tokens = read_field(source, filename, "energy_reference", num_types, num_types)
                references = [double_value(token, where) for token in tokens]
            if source:
                raise ValueError(f"{filename}: unsupported field '{next(iter(source))}'")
            data = []
            sizes = (("parameters", parameters), ("q_scaler", dim), ("zbl_parameters", zbl_count))
            for key, count in sizes:
                values = blocks.get(key, [])
                if len(values) != count:
                    raise ValueError(f"{filename}: expected {count} {key} values, found {len(values)}")
                data.extend(values)
        else:
            data = read_legacy_data(source, filename, parameters, dim, zbl_count)
        if flexible_zbl:
            for index in range(parameters + dim, expected, 10):
                inner = float_value(data[index], str(filename))
                outer = float_value(data[index + 1], str(filename))
                if inner < 0.0 or outer <= inner:
                    raise ValueError(f"{filename}: each flexible ZBL pair requires 0 <= inner < outer")

    if is_nep3:
        # Expand w0, b0 and w1 for each element; keep the shared output bias once.
        data = data[:ann_size] * num_types + data[ann_size:]
        parameters += (num_types - 1) * ann_size

    if any(references):
        if len(set(references)) == 1:
            bias = num_types * ann_size + globals_count - 1
            data[bias] = shifted_bias(data[bias], references[0])
        else:
            data = add_reference_neurons(data, references, n1, dim, extra_outputs)
            ann[0] = str(n1 + 1)
            parameters = len(data) - dim - zbl_count

    return {
        "version": 3 if is_nep3 else 4,
        "name": name,
        "tag": tag,
        "elements": elements,
        "fields": fields,
        "parameters": parameters,
        "dim": dim,
        "angular_dim": angular_dim,
        "zbl_count": zbl_count,
        "data": data,
        "references": 0 if tensor else num_types,
    }


def shifted_bias(token, reference):
    where = "adjusted output bias"
    from_double = str(float(token) - reference)
    from_float = str(float_value(token, "output bias") - reference)
    if float_value(from_double, where) == float_value(from_float, where):
        return from_double
    return from_float


def add_reference_neurons(data, references, neurons, dim, extra_outputs):
    if neurons == MAX_NEURONS:
        raise ValueError(f"distinct energy references require more than {MAX_NEURONS} neurons")
    ann_size = neurons * (dim + 2 + extra_outputs)
    expanded = []
    for t, reference in enumerate(references):
        weight = str(reference)
        float_value(weight, "energy_reference")
        start = t * ann_size
        end = start + neurons * dim
        expanded.extend(data[start:end])
        expanded.extend(["0"] * dim)
        for value in ["-20", weight] + ["0"] * extra_outputs:
            expanded.extend(data[end:end + neurons])
            expanded.append(value)
            end += neurons
    expanded.extend(data[len(references) * ann_size:])
    return expanded


def reorder_descriptors(values, model, reverse=False):
    fields = dict(model["fields"])
    nr, na = map(int, fields["n_max"])
    br, ba = map(int, fields["basis_size"])
    sizes = ((nr + 1) * (br + 1), (na + 1) * (ba + 1))
    pairs = len(model["elements"])**2
    offset = model["parameters"] - pairs * sum(sizes)
    reordered = list(values[:offset])
    for size in sizes:
        stride = size if reverse else pairs
        for column in range(stride):
            reordered.extend(values[offset + column:offset + pairs * size:stride])
        offset += pairs * size
    reordered.extend(values[offset:])
    return reordered


def legacy_text(model):
    elements = model["elements"]
    lines = [f"{model['tag']} {len(elements)} " + " ".join(elements)]
    for name, values in model["fields"]:
        label = "ANN" if name == "ann" else name
        lines.append(label + " " + " ".join(values))
    lines.extend(reorder_descriptors(model["data"], model, reverse=True))
    return "\n".join(lines) + "\n"


def model_text(model):
    elements = model["elements"]
    lines = [f"nep {len(elements)} " + " ".join(elements), "format_version 1", "model " + model["name"]]
    lines.extend(name + " " + " ".join(values) for name, values in model["fields"])
    if model["references"]:
        lines.append("energy_reference " + " ".join(["0"] * model["references"]))
    data = reorder_descriptors(model["data"], model)
    offset = 0
    for name, count in (
        ("parameters", model["parameters"]),
        ("q_scaler", model["dim"]),
        ("zbl_parameters", model["zbl_count"]),
    ):
        if count:
            lines.append(f"@ {name} {count}")
            lines.extend(data[offset:offset + count])
            offset += count
    return "\n".join(lines) + "\n"


def restart_text(filename, model):
    if model["version"] == 3:
        raise ValueError(f"{filename}: NEP3 restart conversion is not supported")
    references = model["references"]
    lines = ["nep_restart", f"energy_reference {references}" + " 0" * references,
             f"parameters {model['parameters']}"]
    count = 0
    with filename.open(encoding="utf-8-sig") as stream:
        for where, tokens in records(stream):
            if len(tokens) != 2:
                raise ValueError(f"{where}: expected a legacy restart with two columns (mu sigma)")
            if count == model["parameters"]:
                raise ValueError(f"{where}: unexpected data after {count} mu/sigma pairs")
            float_value(tokens[0], where)
            if float_value(tokens[1], where) < 0.0:
                raise ValueError(f"{where}: sigma must be nonnegative")
            lines.append(" ".join(tokens))
            count += 1
    if count != model["parameters"]:
        raise ValueError(f"{filename}: expected {model['parameters']} mu/sigma pairs, found {count}")
    lines[3:] = reorder_descriptors(lines[3:], model)
    return "\n".join(lines) + "\n"


def same_file(first, second):
    return first.resolve() == second.resolve() or (
        first.exists() and second.exists() and first.samefile(second)
    )


def check_output_paths(inputs, outputs, force):
    for i, output in enumerate(outputs):
        if any(same_file(output, source) for source in inputs):
            raise ValueError(f"{output}: output must not overwrite an input file")
        if any(same_file(output, previous) for previous in outputs[:i]):
            raise ValueError("model and restart outputs must be different files")
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError(f"{output}: output must be a regular file")
        if output.exists() and not force:
            raise ValueError(f"{output}: output exists; use --force to overwrite it")
        if not output.parent.is_dir():
            raise ValueError(f"{output}: output directory does not exist")


def write_outputs(outputs, force):
    temporary = []
    try:
        for path, text in outputs:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                prefix=".nep_converter_", delete=False,
            ) as stream:
                temporary.append((Path(stream.name), path))
                stream.write(text)
        for source, target in temporary:
            if not force and target.exists():
                raise ValueError(f"{target}: output exists; use --force to overwrite it")
            os.replace(source, target)
    finally:
        for source, _ in temporary:
            if source.exists():
                source.unlink()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Automatically detects legacy NEP3/NEP4 from the model header. "
            "Supports single-hidden-layer NEP3 energy models (with or without ZBL), "
            "and standard NEP4, temperature, charge1/2/3, dipole, polarizability, "
            "vdW and charge-vdW models. Forward conversion sets energy references to zero. "
            "Expands the shared NEP3 network into identical element-specific networks. "
            "Reverse conversion folds equal references into the common bias and adds one "
            "constant hidden neuron per element for distinct references. Legacy float32 "
            "evaluation may round the energies. Only smooth_cutoff 1 is supported. "
            "NEP3 restarts and NEP5 models are not supported. "
            "Conversion does not extend native MD support or preserve an old training trajectory."
        ),
    )
    parser.add_argument("input", type=Path, help="input model file")
    parser.add_argument("output", type=Path, help="output model file")
    parser.add_argument("--reverse", action="store_true", help="convert format_version 1 to legacy NEP4")
    parser.add_argument("--restart", type=Path, help="optional matching legacy NEP4 restart")
    parser.add_argument("--restart-output", type=Path, help="new-format restart file")
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args()
    if args.reverse and (args.restart or args.restart_output):
        parser.error("--reverse converts models only and cannot be used with restart options")
    if (args.restart is None) != (args.restart_output is None):
        parser.error("--restart and --restart-output must be supplied together")
    try:
        inputs = [args.input] + ([args.restart] if args.restart else [])
        outputs = [args.output] + ([args.restart_output] if args.restart_output else [])
        check_output_paths(inputs, outputs, args.force)
        model = read_model(args.input, args.reverse)
        results = [(args.output, legacy_text(model) if args.reverse else model_text(model))]
        if args.restart:
            results.append((args.restart_output, restart_text(args.restart, model)))
        write_outputs(results, args.force)
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    print(f"{args.input} -> {args.output}: {model['name']}, "
          f"{len(model['elements'])} elements, {model['parameters']} parameters")
    if args.reverse:
        neurons = int(dict(model["fields"])["ann"][0])
        print(f"Legacy output: {model['tag']}, ANN {neurons} 0")
        if neurons > 120 or model["dim"] > 103 or model["angular_dim"] > 90:
            print("Warning: check the neuron and descriptor limits of the target NEP4 reader.",
                  file=sys.stderr)
        if model["name"] in ("qnep3", "nep_vdw", "qnep3_vdw"):
            print(f"Warning: verify that the target reader supports '{model['tag']}'.", file=sys.stderr)
    if args.restart:
        print(f"{args.restart} -> {args.restart_output}: {model['parameters']} mu/sigma pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
