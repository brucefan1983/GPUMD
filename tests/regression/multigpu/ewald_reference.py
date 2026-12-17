# Copyright 2017 Zheyong Fan and GPUMD development team
# This file is part of GPUMD.
# GPUMD is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# GPUMD is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
# You should have received a copy of the GNU Lesser General Public License
# along with GPUMD. If not, see <https://www.gnu.org/licenses/>.
# Major contributors: Zheyong Fan (Ewald wave-vector partition tests).


"""Build input and fixed-frame diagnostics for direct charge Ewald comparisons."""

import argparse
from pathlib import Path
import shutil
import subprocess

from cases import only_frame
from checks import exact
from qnep import check, compare, LIMITS, read_results


def promote(source, target):
    text = source.read_text(encoding='utf-8')
    for name in ('temp_energy_sum', 'temp_D_real_sum'):
        old = 'float ' + name + ' = 0.0f;'
        exact(text.count(old) == 1, 'Expected the original single-device Ewald source')
        text = text.replace(old, 'double ' + name + ' = 0.0;')
    with target.open('x', encoding='utf-8') as out:
        out.write(text)


def run_single(root, fixture, name, executable, initial):
    destination = root / name
    destination.mkdir()
    for file in ('model.xyz', 'potential.txt', 'run.in'):
        shutil.copyfile(fixture / file, destination / file)
    with (destination / 'run.log').open('w', encoding='utf-8') as output:
        subprocess.run([str(executable.resolve())], cwd=destination, stdout=output,
                       stderr=subprocess.STDOUT, check=True, timeout=900)
    return read_results(destination, initial)


def audit(root, original, candidate):
    for mode in (1, 2, 3):
        prefix = f'qnep{mode}-p'
        fixture = root / (prefix + '1') / 'single'
        initial = only_frame(fixture / 'model.xyz')
        reference, _ = read_results(fixture, initial)
        old = run_single(root, fixture, prefix + 'original', original, initial)
        new = run_single(root, fixture, prefix + 'candidate', candidate, initial)
        print(f'qNEP{mode} ordinary vs original', compare(new, old, initial['n']), 'PASS')

        def delta(frames):
            return max(abs(x - y) for frame, before in zip(frames, old[0])
                       for x, y in zip(frame['potential'], before['potential']))

        print(f'qNEP{mode} energy vs original (diagnostic) FP64={delta(reference):.4g}', end='')
        for count in (2, 3, 4):
            path = root / (prefix + str(count)) / 'zheyong'
            actual, _ = read_results(path, initial)
            for frame, before in zip(actual, old[0]):
                for key in ('charge', 'force', 'virial'):
                    check(f'qNEP{mode} original {key}', frame[key], before[key], LIMITS[key])
            print(f' P={count}:{delta(actual):.4g}', end='')
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    ref = modes.add_parser('promote')
    ref.add_argument('source', type=Path)
    ref.add_argument('target', type=Path)
    diagnostics = modes.add_parser('audit')
    for name in ('root', 'original', 'candidate'):
        diagnostics.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == 'promote':
        promote(args.source, args.target)
    else:
        audit(args.root, args.original, args.candidate)


if __name__ == '__main__':
    main()
