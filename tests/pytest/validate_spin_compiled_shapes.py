#!/usr/bin/env python3
# Copyright 2017 Zheyong Fan and GPUMD development team
# This file is part of GPUMD.
# GPUMD is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# GPUMD is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
# You should have received a copy of the GNU Lesser General Public License
# along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.

"""Compare generic and compiled spin at high spin order and high angular rank."""
import argparse
import json
import random
import re
from pathlib import Path
from spin_training_helpers import maximum_error
from validate_spin_model import FIXTURE, INPUT, execute, training_xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', required=True, type=Path)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    template = (FIXTURE/'c3l2s2.nep').read_text().split('@ parameters')[0]
    cases = json.loads((FIXTURE/'c3l2s2.json').read_text())['cases']
    xyz = ''.join(training_xyz(case) for case in cases.values())
    # FP64 autograd reference for the seeded models below: E/atom, first Fe
    # force and magnetic force, then the nine Cartesian virial components/atom.
    triclinic_reference = {
        3: [-0.093372810, 0.008088197, 0.004969645, 0.004590185, 0.068694857, -0.036129852, 0.097424615,
            -0.015086823, 0.006408705, -0.000218914, 0.005709537, -0.011065506, 0.004483228, 0.000339082, 0.004535380, -0.003353500],
        4: [-0.069951015, 0.010821427, -0.013008111, 0.003552373, -0.038673555, 0.018705025, -0.051425240,
            0.016128310, 0.000278577, 0.001280042, 0.000009971, 0.001791774, -0.000612517, 0.001439555, -0.000356028, 0.013009128],
    }
    report = {}
    for C,L,S,response,tail in [
        (2,1,4,14,52),
        (1,4,1,15,30),
        (1,3,2,16,55),
        (3,3,2,46,165),
        (3,4,2,58,222),
        (2,4,4,40,418),
    ]:
        dim = 30+response
        count = 3*(32*dim+64)+1+810+9*C*9+tail
        header = template
        for key,value in [('spin_n_max',C-1),('spin_l_max',L),('spin_order',S)]:
            header = re.sub(rf'(?m)^{key} .*$', f'{key} {value}', header)
        rng = random.Random(3401)
        model = header + f'@ parameters {count}\n'
        model += ''.join(f'{rng.uniform(-.1,.1):.9g}\n' for _ in range(count))
        model += f'@ q_scaler {dim}\n' + '1\n'*dim
        dirs = []
        for jit in (0,1):
            directory = args.workdir/f'c{C}l{L}s{S}-jit{jit}'
            text = INPUT.format(N=C-1,L=L,S=S) + f'prediction 1\noutput_descriptor 1\nnep_compile {jit}\n'
            execute(directory, text, xyz, model)
            if jit:
                assert 'Spin aggregate JIT ready:' in (directory/'stdout.log').read_text()
            dirs.append(directory)
        errors = {}
        for file in ('energy_train.out','force_train.out','mforce_train.out',
                     'virial_train.out','descriptor.out'):
            a,b = [[float(x) for x in (d/file).read_text().split()] for d in dirs]
            error = maximum_error(a, b)
            assert error < 1e-4, (C,L,S,file,error)
            errors[file] = error
        if C == 3 and S == 2:
            frame = list(cases).index('triclinic')
            atom = sum(len(case['types']) for case in list(cases.values())[:frame])
            actual = []
            for field, row, width in [('energy',frame,1), ('force',atom,3),
                                      ('mforce',atom,3), ('virial',frame,9)]:
                lines = (dirs[1]/f'{field}_train.out').read_text().splitlines()
                actual.extend(map(float, lines[row].split()[:width]))
            errors['triclinic_FP64'] = maximum_error(actual, triclinic_reference[L])
            assert errors['triclinic_FP64'] < 2e-6, (L, actual)
        report[f'c{C}l{L}s{S}'] = errors
    (args.workdir/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
