#!/usr/bin/env python3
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

"""Build and run the 11 single-GPU CUDA unit tests after make gpumd in src/."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory


TESTS = Path(__file__).resolve().parent
SRC = Path(__file__).resolve().parents[3] / 'src'

# Use only the required clean2 objects, never a program entry point.
CELLS = ('force/partition/cell_list', 'utilities/gpu_scan')
ATOMS = CELLS + ('force/partition/partition', 'force/partition/neighbors',
                 'force/partition/transfer', 'model/box', 'force/neighbor')
FFT = ('force/partition/fft_transpose', 'force/partition/distributed_fft')
MESH = ATOMS + FFT + ('force/pppm_mesh',)
SOLVER = MESH + ('force/pppm_spectrum', 'force/pppm', 'force/pppm_partition')
UNITS = {
    'partition_transfer': (('force/partition/transfer',), 'Partition transfer: PASS'),
    'partition_cell_list': (CELLS, 'Partition cell lists: PASS'),
    'atom_partitioner': (ATOMS, 'Atom partitioner: PASS'),
    'partition_executor': (ATOMS, 'Partition: PASS'),
    'fft_transpose': (('force/partition/fft_transpose',), 'FFT slab layout and exact transpose: PASS'),
    'distributed_fft': (FFT, 'Distributed 3D FFT: PASS'),
    'pppm_mesh': (MESH, 'PPPM interpolation, adjoint identity and FFT round trip: PASS'),
    'pppm_spectrum': (FFT + ('force/pppm', 'force/pppm_spectrum', 'model/box'),
                      'PPPM spectra, seven totals and single-device plan reuse: PASS'),
    'pppm_partition': (SOLVER, 'PPPM reciprocal solver, 4/10 fields, neutralization '
                       'and charge derivative: PASS'),
    'pppm_vdw': (SOLVER, None),
    'ewald_partition': ((), 'Ewald charge, nine virials, box changes and empty slices: PASS'),
}


def check_result(name, output):
    if re.search(r'\b(FAIL|FAILED|SKIP|SKIPPED)\b|GPUFFT error:|CUDA Error:', output):
        raise ValueError('failure or skip in unit output')
    if name == 'pppm_vdw':
        # No final summary in this test. Require both field counts.
        for fields in (4, 10):
            pattern = rf'^Dispersion P=2 fields={fields} .* PASS$'
            if not re.search(pattern, output, re.MULTILINE):
                raise ValueError(f'missing dispersion PASS for fields={fields}')
    elif not output.rstrip().rsplit('\n', 1)[-1].startswith(UNITS[name][1]):
        raise ValueError('missing final PASS marker')


def compile_cuda(command, cwd, log):
    log.write('$ ' + shlex.join(list(map(str, command))) + '\n')
    log.flush()
    subprocess.run(command, cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=900)


def run_suite(baseline, output, work, arch, jobs):
    # Recompile the unmodified serial algorithms. Both sides exchange GPU_Vector
    # objects, whose layout changed in clean2, so share clean2's utility headers.
    original = work / 'baseline'
    original.mkdir()
    flags = ['nvcc', '-std=c++14', '-O3', f'-arch={arch}', '-DDEBUG', '-UNDEBUG', '-I', SRC]

    def compile_extra(algorithm, source, defines, *, from_master):
        obj = work / (algorithm + '.o')
        with (output / (algorithm + '.build.log')).open('w') as log:
            if from_master:
                for path in (source, source.with_suffix('.cuh')):
                    target = original / path.name
                    shutil.copyfile(path, target)
                    log.write(f'{hashlib.sha256(target.read_bytes()).hexdigest()}  {path}\n')
                source = original / source.name
                if source.read_bytes() == (SRC / 'force' / source.name).read_bytes():
                    raise ValueError(f'{source.name} matches clean2, expected independent master')
            compile_cuda([*flags, *defines, '-c', source, '-o', obj], work, log)
        return obj

    def build(name):
        objects = [SRC / (module + '.o') for module in UNITS[name][0]]
        options = []
        if name in ('pppm_spectrum', 'pppm_partition'):
            options = ['-DGPUMD_PPPM_REFERENCE', '-I', work]
            objects.append(pppm.result())
        elif name == 'ewald_partition':
            objects.extend((ewald.result(), split.result()))
        exe = work / ('test_' + name)
        with (output / (exe.name + '.build.log')).open('w') as log:
            compile_cuda([*flags, *options, TESTS / (exe.name + '.cu'), *objects,
                          '-lcufft', '-o', exe], work, log)
            log.write(f'{hashlib.sha256(exe.read_bytes()).hexdigest()}  {exe.name}\n')
        return exe

    # Only the three exceptional translation units need rebuilding. Keep
    # EwaldPartition's name intact while hiding clean2's serial Ewald class.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pppm = pool.submit(compile_extra, 'original_pppm', baseline / 'pppm.cu',
                           ['-DPPPM=OriginalPPPM'], from_master=True)
        ewald = pool.submit(compile_extra, 'original_ewald', baseline / 'ewald.cu',
                            [], from_master=True)
        split = pool.submit(compile_extra, 'split_ewald', SRC / 'force/ewald.cu',
                            ['-DEwald=EwaldCandidate'], from_master=False)
        builds = {name: pool.submit(build, name) for name in UNITS}

    passed = 0
    for name, result in builds.items():
        path = output / f'test_{name}.log'
        try:
            with path.open('w') as log:
                subprocess.run([result.result()], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=900)
            check_result(name, path.read_text(errors='replace'))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f'FAIL test_{name}  {error}  (logs in {output})', flush=True)
        else:
            passed += 1
            print(f'PASS test_{name}', flush=True)
    print(f'CUDA unit tests: {passed}/{len(UNITS)} passed')
    return int(passed != len(UNITS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path, help='master repository root')
    parser.add_argument('--output', required=True, type=Path, help='directory for build and test logs')
    parser.add_argument('--arch', default='sm_89')
    parser.add_argument('--jobs', default=1, type=int, help='parallel compiler jobs')
    args = parser.parse_args()
    if not re.fullmatch(r'sm_[0-9]{2,3}a?', args.arch):
        parser.error('Expected --arch sm_89 or another CUDA sm architecture')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix='build-') as tmp:
        return run_suite(args.baseline.resolve() / 'src/force', output, Path(tmp), args.arch, args.jobs)


if __name__ == '__main__':
    raise SystemExit(main())
