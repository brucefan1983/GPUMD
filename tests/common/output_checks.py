"""Strict native output checks shared by differential and correctness tests.

No dependency on GPUMD runners, calorine, ASE, or NumPy. Keep exact comparisons
byte-exact and numerical comparisons explicit and structure-preserving.
"""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple


NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?(?![A-Za-z0-9_])"
)
NONFINITE_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:nan|inf(?:inity)?)(?![A-Za-z_])", re.I)
_RUN_VALUE = rb"\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?"
_RUN_ROW = (rb" +" + _RUN_VALUE) * 3 + rb"\r?\n"
RUN_PERFORMANCE_RE = re.compile(
    rb"^Run performance: \d+ atoms?, (?P<steps>\d+) steps?, "
    rb"(?P<devices>1 GPU(?:, \d+ logical partitions along [xyz])?|\d+ GPUs along [xyz])\r?\n"
    rb"-{63}\r?\nSection +Wall time \(s\) +ms/step +% Total\r?\n-{63}\r?\n"
    + rb"Force" + _RUN_ROW
    + rb"Integration" + _RUN_ROW
    + rb"Measurement" + _RUN_ROW
    + rb"Other" + _RUN_ROW
    + rb"-{63}\r?\nTotal +(?P<elapsed>" + _RUN_VALUE + rb")" + (rb" +" + _RUN_VALUE) * 2 + rb"\r?\n"
    + rb"-{63}\r?\nThroughput +(?P<rate>" + _RUN_VALUE + rb") atom\*step/s\r?\n"
    + rb"Simulation speed +" + _RUN_VALUE + rb" ns/day\r?\n",
    re.MULTILINE,
)
IGNORED_STDOUT_LINES = (
    re.compile(rb"^\*\s+version \d+(?:\.\d+)*(?:[-+][A-Za-z0-9_.-]+)?\s+\*$"),
    re.compile(rb"^\s*Time used(?: for this run)?\s*=.*$"),
    re.compile(rb"^\s*Time used for (?:initialization|training|predicting)\s*=.*$"),
    re.compile(rb"^\s*Speed of this run\s*=.*$"),
    re.compile(rb"^    Compilation time: [0-9]+\.[0-9]+ s\.$"),
)
IGNORED_STDERR_LINES = (
    re.compile(rb"^\s*File:\s+.*$"),
    re.compile(rb"^\s*Line:\s+\d+\s*$"),
)


class ComparisonError(RuntimeError):
    """A run violates its contract or differs from the other executable."""


class TextDiffRecorder(Protocol):
    def text_diff(self, label: str, left: str, right: str,
                  left_name: str = "baseline", right_name: str = "candidate") -> str: ...


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_xyz_output(text: str, label: str) -> None:
    lines = text.splitlines()
    cursor = 0
    frames = 0
    while cursor < len(lines):
        if not lines[cursor].strip():
            raise ComparisonError(f"{label}: blank line where an XYZ atom count was expected")
        try:
            number_of_atoms = int(lines[cursor].strip())
        except ValueError as exc:
            raise ComparisonError(f"{label}: invalid XYZ atom count at line {cursor + 1}") from exc
        if number_of_atoms <= 0:
            raise ComparisonError(f"{label}: XYZ atom count must be positive")
        frame_end = cursor + number_of_atoms + 2
        if frame_end > len(lines):
            raise ComparisonError(f"{label}: truncated XYZ frame {frames + 1}")
        for line_number in range(cursor + 2, frame_end):
            fields = lines[line_number].split()
            if len(fields) < 4:
                raise ComparisonError(
                    f"{label}: malformed XYZ atom record at line {line_number + 1}"
                )
            try:
                coordinates = [float(value) for value in fields[1:4]]
            except ValueError as exc:
                raise ComparisonError(
                    f"{label}: non-numeric XYZ coordinate at line {line_number + 1}"
                ) from exc
            if not all(math.isfinite(value) for value in coordinates):
                raise ComparisonError(
                    f"{label}: non-finite XYZ coordinate at line {line_number + 1}"
                )
        cursor = frame_end
        frames += 1
    if frames == 0:
        raise ComparisonError(f"{label}: no XYZ frames")


def validate_csv_output(text: str, label: str) -> None:
    rows = [row for row in csv.reader(text.splitlines()) if row]
    if len(rows) < 2:
        raise ComparisonError(f"{label}: CSV must contain a header and at least one data row")
    width = len(rows[0])
    if width < 2 or any(len(row) != width for row in rows[1:]):
        raise ComparisonError(f"{label}: inconsistent CSV column count")
    if any(not cell.strip() for row in rows for cell in row):
        raise ComparisonError(f"{label}: CSV contains an empty cell")
    for row_number, row in enumerate(rows[1:], start=2):
        try:
            values = [float(cell) for cell in row]
        except ValueError as exc:
            raise ComparisonError(
                f"{label}: non-numeric CSV data at row {row_number}"
            ) from exc
        if not all(math.isfinite(value) for value in values):
            raise ComparisonError(
                f"{label}: non-finite CSV data at row {row_number}"
            )


def validate_yaml_output(text: str, label: str) -> None:
    content_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not content_lines or any(":" not in line for line in content_lines):
        raise ComparisonError(f"{label}: malformed flat YAML output")
    for line_number, line in enumerate(content_lines, start=1):
        key, value_text = line.split(":", 1)
        if not key.strip() or not value_text.strip():
            raise ComparisonError(
                f"{label}: empty YAML key or value at content line {line_number}"
            )
        try:
            value = float(value_text)
        except ValueError as exc:
            raise ComparisonError(
                f"{label}: non-numeric YAML value at content line {line_number}"
            ) from exc
        if not math.isfinite(value):
            raise ComparisonError(
                f"{label}: non-finite YAML value at content line {line_number}"
            )


def validate_generated_output(
    path: Path, relative_path: str, label: str, allow_empty: bool = False,
    require_utf8: bool = False,
) -> None:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ComparisonError(f"{label}: cannot read generated output: {exc}") from exc
    if not data:
        if allow_empty:
            return
        raise ComparisonError(f"{label}: generated output is empty")
    suffix = Path(relative_path).suffix.lower()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        if require_utf8 or suffix in (".xyz", ".csv", ".yaml", ".yml"):
            raise ComparisonError(f"{label}: expected UTF-8 text output")
        return
    if NONFINITE_RE.search(text):
        raise ComparisonError(f"{label}: generated text contains NaN or Inf")
    numeric_tokens = [float(match.group(0)) for match in NUMBER_RE.finditer(text)]
    if not all(math.isfinite(value) for value in numeric_tokens):
        raise ComparisonError(f"{label}: generated numeric token overflows to NaN or Inf")
    if suffix == ".xyz":
        validate_xyz_output(text, label)
    elif suffix == ".csv":
        validate_csv_output(text, label)
    elif suffix in (".yaml", ".yml"):
        validate_yaml_output(text, label)


def filter_stream_lines(
    data: bytes, patterns: Sequence[re.Pattern[bytes]]
) -> bytes:
    kept: List[bytes] = []
    for line in data.splitlines(keepends=True):
        body = line.rstrip(b"\r\n")
        if not any(pattern.match(body) for pattern in patterns):
            kept.append(line)
    return b"".join(kept)


def normalize_stdout(data: bytes) -> bytes:
    """Remove declared metadata."""
    return filter_stream_lines(RUN_PERFORMANCE_RE.sub(b"", data), IGNORED_STDOUT_LINES)


def normalize_stderr(data: bytes) -> bytes:
    """Remove only internal source-file and source-line location fields."""
    return filter_stream_lines(data, IGNORED_STDERR_LINES)


def first_different_byte(left: bytes, right: bytes) -> Tuple[int, Optional[int], Optional[int]]:
    for index, (left_byte, right_byte) in enumerate(zip(left, right)):
        if left_byte != right_byte:
            return index, left_byte, right_byte
    index = min(len(left), len(right))
    return (
        index,
        left[index] if index < len(left) else None,
        right[index] if index < len(right) else None,
    )


def byte_label(value: Optional[int]) -> str:
    return "EOF" if value is None else f"0x{value:02x}"


def compare_exact_bytes(
    left: bytes,
    right: bytes,
    label: str,
    recorder: TextDiffRecorder,
    left_name: str = "baseline",
    right_name: str = "candidate",
) -> Dict[str, Any]:
    if left == right:
        return {"mode": "exact", "bytes": len(left), "sha256": sha256_bytes(left)}
    try:
        left_text = left.decode("utf-8")
        right_text = right.decode("utf-8")
        if "\x00" in left_text or "\x00" in right_text:
            raise ValueError("NUL marks binary data")
    except (UnicodeDecodeError, ValueError):
        offset, left_byte, right_byte = first_different_byte(left, right)
        raise ComparisonError(
            f"{label}: binary output differs at byte offset {offset}: "
            f"{byte_label(left_byte)} != {byte_label(right_byte)} "
            f"({left_name} size={len(left)}, {right_name} size={len(right)})"
        )
    diff_path = recorder.text_diff(
        label, left_text, right_text, left_name, right_name
    )
    raise ComparisonError(f"{label}: text differs; unified diff: {diff_path}")


def compare_numeric_text(
    left_text: str,
    right_text: str,
    label: str,
    rtol: float,
    atol: float,
    recorder: TextDiffRecorder,
) -> Dict[str, Any]:
    if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
        raise ComparisonError(f"{label}: numeric tolerances must be finite and non-negative")
    if NONFINITE_RE.search(left_text) or NONFINITE_RE.search(right_text):
        raise ComparisonError(f"{label}: NaN or Inf is not allowed")
    left_numbers = [float(match.group(0)) for match in NUMBER_RE.finditer(left_text)]
    right_numbers = [float(match.group(0)) for match in NUMBER_RE.finditer(right_text)]
    if not all(math.isfinite(value) for value in left_numbers + right_numbers):
        raise ComparisonError(f"{label}: parsed numeric field overflows to NaN or Inf")
    left_skeleton = NUMBER_RE.sub("<N>", left_text)
    right_skeleton = NUMBER_RE.sub("<N>", right_text)
    if left_skeleton != right_skeleton:
        diff_path = recorder.text_diff(label, left_skeleton, right_skeleton)
        raise ComparisonError(
            f"{label}: non-numeric text differs; unified diff: {diff_path}"
        )
    if len(left_numbers) != len(right_numbers):
        raise ComparisonError(
            f"{label}: numeric field count differs ({len(left_numbers)} != {len(right_numbers)})"
        )
    max_abs = 0.0
    max_rel = 0.0
    for index, (left_value, right_value) in enumerate(
        zip(left_numbers, right_numbers), start=1
    ):
        difference = abs(left_value - right_value)
        scale = max(abs(left_value), abs(right_value))
        relative = difference / scale if scale else 0.0
        max_abs = max(max_abs, difference)
        max_rel = max(max_rel, relative)
        if not math.isclose(left_value, right_value, rel_tol=rtol, abs_tol=atol):
            raise ComparisonError(
                f"{label}: numeric field {index} differs: "
                f"{left_value:.17g} vs {right_value:.17g} "
                f"(abs={difference:.3e}, rel={relative:.3e}, "
                f"rtol={rtol:.3e}, atol={atol:.3e})"
            )
    return {
        "mode": "numeric",
        "rtol": rtol,
        "atol": atol,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "numeric_fields": len(left_numbers),
    }


def snapshot_flat_inputs(directory: Path) -> Dict[str, str]:
    """Hash the immutable, flat native-test inputs."""
    entries = list(directory.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise ComparisonError(f"{directory}: staged inputs must be regular files")
    return {path.name: sha256_file(path) for path in entries}


def validate_flat_run_directory(directory, initial, outputs, label,
                                *, allow_empty_outputs=(), require_utf8=False):
    """Validate complete file inventory, input integrity, and generated outputs."""
    entries = list(directory.iterdir())
    unsafe = [path.name for path in entries if path.is_symlink() or not path.is_file()]
    if unsafe:
        raise ComparisonError(f"{label}: unexpected non-regular paths: {unsafe}")
    expected = set(initial) | set(outputs)
    actual = {path.name for path in entries}
    if actual != expected:
        raise ComparisonError(
            f"{label}: generated-file inventory differs; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    for name, digest in initial.items():
        if sha256_file(directory / name) != digest:
            raise ComparisonError(f"{label}: input changed: {name}")
    for name in outputs:
        validate_generated_output(directory / name, name, f"{label}:{name}",
                                  allow_empty=name in allow_empty_outputs,
                                  require_utf8=require_utf8)
