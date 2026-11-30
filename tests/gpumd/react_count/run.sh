#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O2 -std=c++14 -x c++ test_core.cpp -o test_core
g++ -O2 -std=c++14 test_box.cpp -o test_box
rm -rf out
mkdir -p out
./test_core water25.xyz out/water mutual
./test_core diamond320.xyz out/diamond reax
./test_core water25.xyz out/append mutual
./test_core water25.xyz out/append mutual
./test_core event.xyz out/event reax
./test_core event.xyz out/event_reset reax
./test_core event.xyz out/event_reset reax
./test_box geometry out/geometry
./test_box triclinic out/triclinic
./test_box duplicate out/duplicate
./test_box introduced out/introduced
if ./test_box unmapped out/unmapped > out/unmapped.log 2>&1; then
  echo "an unmapped absent type should require an element list" >&2
  exit 1
fi
grep -q "complete element list" out/unmapped.log
./test_box unknown out/unknown > out/unknown.log
./test_box zero out/zero > out/zero.log
# Disabled analysis must not create files or append to existing output.
./test_box zero out/event > out/disabled_append.log
if ./test_box thin out/changing_thin > out/changing_thin.log 2>&1; then
  echo "a shrinking periodic box should have been rejected" >&2
  exit 1
fi
grep -q "too thin" out/changing_thin.log

if ./test_core diamond2.xyz out/thin reax > out/thin.log 2>&1; then
  echo "two-atom diamond should have been rejected" >&2
  exit 1
fi
grep -q "too thin" out/thin.log

if ./test_core vacuum2.xyz out/vacuum reax > out/vacuum.log 2>&1; then
  echo "3000 A vacuum box should have been rejected" >&2
  exit 1
fi
grep -q "cell grid is too large" out/vacuum.log

python3 - <<'PY'
from pathlib import Path

def rows(path):
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line.split())
    return out

water = rows(Path("out/water.species.out"))
assert any(r == ["1", "H2O", "25"] for r in water), water
bond = rows(Path("out/water.bond.out"))
assert any(r == ["1", "O-H", "50"] for r in bond), bond
diamond = rows(Path("out/diamond.coord.out"))
assert any(r == ["1", "C", "4", "320"] for r in diamond), diamond
append = rows(Path("out/append.species.out"))
assert sum(1 for r in append if r[1] == "H2O") == 2, append
events = rows(Path("out/event.events.out"))
assert events == [["2", "0", "2", "1", "H+H", "H2", "1", "1"]], events
reset = rows(Path("out/event_reset.events.out"))
assert [r[1] for r in reset] == ["0", "0"], reset
geometry = rows(Path("out/geometry.species.out"))
assert geometry == [[str(i), "C2", "1"] for i in (1, 2, 3)], geometry
duplicate = rows(Path("out/duplicate.coord.out"))
assert duplicate == [[str(i), "C", str(c), "2" if c == 0 else "0"]
                     for i in (1, 2, 3) for c in range(5)], duplicate
introduced = rows(Path("out/introduced.species.out"))
assert introduced == [["1", "C2", "1"], ["2", "CO", "1"], ["3", "CO", "1"]], introduced
for prefix in ("unknown", "zero"):
    assert not list(Path("out").glob(prefix + ".*.out"))
    log = Path(f"out/{prefix}.log").read_text()
    assert log.count("Warning:") == 1 and "disabled" in log, log
print("react_count core regression: PASS")
PY
python3 verify_geometry.py triclinic.xyz out/triclinic
rm -rf out test_core test_box
