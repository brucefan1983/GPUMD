#!/bin/sh
# Compile and exercise the production host path; no GPU device is required.
set -eu
cd "$(dirname "$0")"
test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM
cuda_root=${CUDA_HOME:-/usr/local/cuda}
if [ -d ../../../src/utilities/nep_io ]; then
  set -- ../../../src/utilities/nep_io/*.cu
  active_nep_test=yes
else
  set -- ../../../src/utilities/compact_nep.cu
  active_nep_test=no
fi
"$cuda_root/bin/nvcc" -x cu -std=c++14 -arch=sm_80 -ccbin /usr/bin/g++ \
  -I../../../src test_box.cpp ../../../src/measure/action.cu \
  ../../../src/utilities/error.cu ../../../src/utilities/read_file.cu \
  "$@" ../../../src/utilities/run_input.cu \
  -o "$test_dir/test_production"
python3 - "$test_dir" "$active_nep_test" <<'PY'
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
active_nep_test = sys.argv[2] == "yes"
binary = str(root / "test_production")

def run(*args, error=None):
    result = subprocess.run([binary, *args], capture_output=True, text=True)
    if error:
        assert result.returncode != 0, args
        assert "Input Error:" in result.stderr and error in result.stderr, result
    else:
        assert result.returncode == 0, result
    return result

prefix = str(root / "geometry")
run("geometry", prefix)
expected = "# step formula count\n1 C2 1\n2 C2 1\n3 C2 1\n"
assert Path(prefix + ".species.out").read_text() == expected
triclinic = str(root / "triclinic")
run("triclinic", triclinic)
subprocess.run(["python3", "verify_geometry.py", "triclinic.xyz", triclinic], check=True)
before = {p: p.read_bytes() for p in root.glob("geometry.*.out")}
result = run("zero", prefix)
assert result.stdout.count("Warning:") == 1
assert before == {p: p.read_bytes() for p in root.glob("geometry.*.out")}
run("duplicate", str(root / "duplicate"))
coord = Path(root / "duplicate.coord.out").read_text().splitlines()[1:]
assert coord == [f"{i} C {c} {2 if c == 0 else 0}"
                 for i in (1, 2, 3) for c in range(5)], coord
if active_nep_test:
    run("introduced", str(root / "introduced"))
    species = Path(root / "introduced.species.out").read_text().splitlines()[1:]
    assert species == ["1 C2 1", "2 CO 1", "3 CO 1"], species
run("unmapped", str(root / "unmapped"), error="complete element list")
for mode in ("zero", "unknown"):
    result = run(mode, str(root / mode))
    assert result.stdout.count("Warning:") == 1
    assert not list(root.glob(mode + ".*.out"))
run("thin", str(root / "thin"), error="too thin")
# Open failures use GPUMD's common my_fopen path.
result = subprocess.run([binary, "geometry", str(root / "missing" / "react")],
                        capture_output=True, text=True)
assert result.returncode != 0 and "Failed to open" in result.stdout, result
run("parse", "10", "react", "events", "yes", "perception", "mutual")
for args, error in [
    (["0", "react"], "interval"),
    (["10", "react", "cutoff", "nan"], "cutoff"),
    (["10", "react", "cutoff", "inf"], "cutoff"),
    (["10", "react", "radius", "C:nan"], "radius"),
    (["10", "react", "radius", "C:inf"], "radius"),
    (["10", "react", "max_neigh", "0"], "max_neigh"),
    (["10", "react", "radius"], "missing a value"),
    (["10", "react", "restart", "state"], "unknown keyword"),
]:
    run("parse", *args, error=error)
print("react_count production Box, warning, output and parser regression: PASS")
PY
