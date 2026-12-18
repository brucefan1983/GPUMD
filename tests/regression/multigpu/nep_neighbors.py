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


"""Check NEP and NEP-Spin neighbor limits with a CUDA -DZHEYONG build on one GPU."""

import argparse
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from checks import TOLERANCES, exact, frames, metric


ROOT = Path(__file__).resolve().parents[3]
MODELS = {'C': ROOT / 'potentials/nep/C_2022_NEP4.txt',
          'Fe': ROOT / 'tests/pytest/fixtures/nep_spin/c3l2s2_fege.nep'}
NEP_GATES = {k: TOLERANCES[k] for k in ('potential', 'force', 'virial')}
SPIN_GATES = {'potential': (5e-6, 0), 'force': (5e-5, 1e-5),
              'mforce': (5e-6, 1e-5), 'virial': (5e-5, 1e-5)}


def run(binary, element, partitions, overflow=None):
    spin = element == 'Fe'
    label = f'{element} P={partitions} {overflow or "at limit"}'
    xyz = ('24\nLattice="256 0 0 0 20 0 0 0 20" pbc="T T T" '
           'Properties=species:S:1:pos:R:3:vel:R:3' + (':spin:R:3' if spin else '') + '\n')
    for center in range(0, 256, 32):
        for dx, y in ((-2.25, 9.75), (0.125, 10), (2.5, 9.875)):
            xyz += f'{element} {(center + dx) % 256} {y} 10 0 0 0'
            xyz += f' {dx * .1} .2 2.4\n' if spin else '\n'
    limits = {'radial': '1 2', 'angular': '2 1', None: '2 2'}
    model, changes = re.subn(r'^(cutoff \S+ \S+) \d+ \d+$', r'\g<1> ' + limits[overflow],
                             MODELS[element].read_text(), flags=re.M)
    exact(changes == 1, f'{element} model must have one cutoff line')
    fields = 'force potential virial' + (' spin mforce' if spin else '')
    with TemporaryDirectory(prefix='gpumd-nep-limits-') as name:
        path = Path(name)
        (path / 'model.xyz').write_text(xyz)
        (path / 'potential.txt').write_text(model)
        (path / 'run.in').write_text(
            'potential potential.txt x\nensemble nve\ntime_step 0\n'
            f'dump_xyz 3 state.xyz precision double {fields}\nrun 3\n')
        env = dict(os.environ, GPUMD_ZHEYONG_PARTITIONS=str(partitions))
        result = subprocess.run([binary], cwd=path, env=env, capture_output=True,
                                text=True, timeout=90)
        log = result.stdout + result.stderr
        failure = f'{label} failed\n{log[-2000:]}'
        if overflow:
            if partitions == 1:
                message = rf'NEP {overflow} neighbor count for atom \d+ is 2, exceeding the model limit of 1\.'
                exact(result.returncode == 1 and 'Input Error:' in log and
                      'CUDA Error:' not in log and re.search(message, log), failure)
            else:
                exact(result.returncode != 0 and 'CUDA Error:' in log and
                      re.search(r'Error code:\s+(715|719)\b', log), failure)
            print(label, 'PASS')
            return
        exact(result.returncode == 0 and re.search(r'number of GPUs = 1\b', log), failure)
        if not spin:
            exact(f'Using {partitions} logical NEP partition' in log, failure)
        frame, = frames(path / 'state.xyz')
        exact(frame['n'] == 24 and max(map(abs, frame['data']['force'])) > 0, failure)
        return frame['data']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--trap', action='store_true',
                        help='Trigger GPU faults in separate processes. Use only on a dedicated GPU without MPS.')
    args = parser.parse_args()
    binary = args.binary.resolve()
    for element in MODELS:
        ref = run(binary, element, 1)
        gates = SPIN_GATES if element == 'Fe' else NEP_GATES
        for count in (2, 4, 8):
            data = run(binary, element, count)
            for key, gate in gates.items():
                diff = metric(data[key], ref[key], *gate)
                exact(not diff['exceedances'], f'{element} P={count} {key} {diff}')
            print(f'{element} P={count} at limit PASS')
        for kind in ('radial', 'angular'):
            run(binary, element, 1, kind)
            if args.trap:
                run(binary, element, 2, kind)
    print('NEP and NEP-Spin neighbor checks PASS')


if __name__ == '__main__':
    main()
