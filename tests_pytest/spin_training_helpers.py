"""Shared fixtures and helpers for Spin training tests."""

import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEP = Path(os.environ.get("NEP_COMMAND", ROOT / "src" / "nep"))

NEP_IN = """\
type 2 Fe Ge
version 4
model nep_spin
spin_version 1
spin_type Fe
cutoff 6.0 5.0
n_max 0 0
basis_size 0 0
l_max 2 0 0
neuron 4
spin_compress 2
spin_l_max 2
spin_cutoff 6.0
spin_order 2
spin_soc 1
lambda_f 1.0
lambda_v 0.1
lambda_m 1.0
lambda_tau 0.5
population 10
batch 3
generation 1
output_interval 1
save_potential 1 0 0
"""

TRAIN_XYZ = """\
4
Lattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3 energy=-4.0 virial="0 0 0 0 0 0 0 0 0"
Fe 1.0 1.0 1.0 0 0 0 1.0 0.1 0.0 0.2 -0.1 0.05
Fe 2.2 1.1 1.0 0 0 0 0.8 -0.2 0.1 -0.1 0.2 -0.05
Ge 1.4 2.3 1.1 0 0 0 0.0 0.0 0.0 9.0 9.0 9.0
Ge 2.8 2.1 1.4 0 0 0 0.0 0.0 0.0 9.0 9.0 9.0
4
Lattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3 energy=-2.0 virial="0 0 0 0 0 0 0 0 0"
Fe 1.2 1.0 1.0 0 0 0 0.9 0.0 0.2 0.1 0.0 -0.2
Ge 2.1 1.4 1.0 0 0 0 0.0 0.0 0.0 8.0 8.0 8.0
Ge 1.5 2.4 1.2 0 0 0 0.0 0.0 0.0 8.0 8.0 8.0
Ge 2.8 2.5 1.5 0 0 0 0.0 0.0 0.0 8.0 8.0 8.0
4
Lattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3 energy=-6.0 virial="0 0 0 0 0 0 0 0 0"
Fe 1.0 1.0 1.0 0 0 0 1.0 0.0 0.0 0.0 0.1 0.0
Fe 2.0 1.0 1.0 0 0 0 0.8 0.1 0.0 0.1 0.0 0.0
Fe 1.5 2.0 1.0 0 0 0 0.9 0.0 0.1 0.0 0.0 0.1
Ge 2.5 2.0 1.2 0 0 0 0.0 0.0 0.0 7.0 7.0 7.0
"""


def run(binary, cwd, **env_overrides):
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.update(env_overrides)
    return subprocess.run(
        [str(binary)], cwd=cwd, env=env, capture_output=True, text=True,
        check=False)


def write_case(directory, nep_in=NEP_IN, train_xyz=TRAIN_XYZ):
    directory.mkdir()
    (directory / "nep.in").write_text(nep_in)
    (directory / "train.xyz").write_text(train_xyz)


def response_xyz():
    lines = TRAIN_XYZ.splitlines()
    output = []
    atom_count = int(lines[0])
    for coordinate in (-1.0, 0.0, 1.0):
        output.append(lines[0])
        output.append(
            f"{lines[1]} response_probe=rotation response_group=scan-a "
            f"response_coordinate={coordinate}")
        for atom in range(atom_count):
            fields = lines[2 + atom].split()
            if atom == 0:
                fields[7:10] = [
                    f"{math.cos(coordinate):.16e}",
                    f"{math.sin(coordinate):.16e}",
                    "0.0",
                ]
            output.append(" ".join(fields))
    return "\n".join(output) + "\n"


def columns(path, count, limit=None):
    rows = [
        [float(item) for item in line.split()[:count]]
        for line in path.read_text().splitlines()]
    return rows if limit is None else rows[:limit]


def flatten(values):
    if not isinstance(values, list):
        return [values]
    result = []
    for value in values:
        result.extend(flatten(value))
    return result


def finite_values(values):
    values = flatten(values)
    if not values:
        raise AssertionError("empty numerical result")
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise AssertionError(f"nonfinite value at index {index}: {value}")
    return values


def maximum_error(left, right):
    left = finite_values(left)
    right = finite_values(right)
    if len(left) != len(right):
        raise AssertionError(f"shape mismatch: {len(left)} != {len(right)}")
    return max(abs(a - b) for a, b in zip(left, right))


def parity_tolerance(left, right):
    scale = max(abs(value) for value in finite_values(left) + finite_values(right))
    return 5.0e-5 + 5.0e-6 * scale
