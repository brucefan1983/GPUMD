#!/bin/sh
# Optional regression using the adjacent ReaxTools test assets (read only).
set -eu
cd "$(dirname "$0")"
reax_root=${1:-../../../../reax_tools}
test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM
g++ -O2 -std=c++14 test_core.cpp -o "$test_dir/test_core"
"$test_dir/test_core" "$reax_root/test/combustion.xyz" "$test_dir/reax" reax
python3 "$reax_root/test/combustion_react_count/compare.py" \
  "$test_dir/reax" "$reax_root/test/combustion_react_count/ref"
"$test_dir/test_core" "$reax_root/test/combustion.xyz" "$test_dir/mutual" mutual
python3 - "$test_dir" "$reax_root" <<'PY'
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

root, reax = map(Path, sys.argv[1:])

def rows(path):
    return [s.replace(',', ' ').split() for s in path.read_text().splitlines()
            if s.strip() and not s.startswith('#') and not s.lower().startswith('step')]

for name in ('species', 'bond', 'coord', 'events'):
    got = rows(root / f'mutual.{name}.out')
    ref = rows(reax / 'test/combustion_react_count/out_mutual1' / f'combustion.{name}.csv')
    assert got == ref, f'mutual {name} differs from the LAMMPS mutual reference'
    print(f'mutual {name}: {len(got)} rows, 0 differences')

for mode in ('reax', 'mutual'):
    elements = defaultdict(Counter)
    for step, formula, count in rows(root / f'{mode}.species.out'):
        for symbol, number in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
            elements[int(step)][symbol] += int(number or 1) * int(count)
    assert set(elements) == set(range(1, 1501))
    assert all(c == Counter(C=200, H=600, O=700) for c in elements.values())
    atoms, degree, bonds = Counter(), Counter(), Counter()
    for step, symbol, coordination, count in rows(root / f'{mode}.coord.out'):
        atoms[int(step)] += int(count)
        degree[int(step)] += int(coordination) * int(count)
    for step, pair, count in rows(root / f'{mode}.bond.out'):
        bonds[int(step)] += int(count)
    assert all(atoms[i] == 1500 and degree[i] == 2 * bonds[i] for i in elements)
    events = rows(root / f'{mode}.events.out')
    assert events and all(r[-2:] == ['1', '1'] for r in events)
    print(f'{mode}: all 1500 frames conserve elements; bond/coordination totals agree; '
          'all reported events balance')
print('react_count reference regression: PASS')
PY
