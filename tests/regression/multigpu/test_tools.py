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
# Major contributors: Zheyong Fan (NEP multi-GPU release tests).

import contextlib
import io
import math
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import cases
import checks
import run_tests as cli
import performance
import runner
from specs import Case

REPORT = '''Run performance: {atoms} atoms, {steps} steps, {layout}
---------------------------------------------------------------
Section               Wall time (s)        ms/step      % Total
---------------------------------------------------------------
Force {elapsed:.4e} {ms:.4e} 100.00
Integration 0 0 0
Measurement 0 0 0
Other 0 0 0
---------------------------------------------------------------
Total {elapsed:.4e} {ms:.4e} 100.00
---------------------------------------------------------------
Throughput {rate:.4e} atom*step/s
Simulation speed {speed:.4e} ns/day
---------------------------------------------------------------
'''

EMULATOR = f'REPORT = {REPORT!r}\n' + r'''
import os, re
from pathlib import Path
if os.environ.get('NEP_TEST_EMULATOR_FAIL'):
    print('synthetic loader failure')
    raise SystemExit(127)
gpus = len(os.environ.get('HIP_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES', '0')).split(','))
print('DEBUG is on: fixed seed')
print('number of GPUs =', gpus)
partitions = int(os.environ.get('GPUMD_ZHEYONG_PARTITIONS', gpus))
if partitions > 1:
    print('GPU partitions along x = %d.' % partitions)
for i in range(gpus):
    for j in range(gpus):
        if i != j:
            print(f'GPU-{i} cannot access GPU-{j}.')
lines = Path('model.xyz').read_text().splitlines()
box = re.search(r'Lattice="([^"]+)"', lines[1]).group(1)
atoms = [line.split() for line in lines[2:]]
if 'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1' in lines[1]:
    atoms = [a[:4] + a[5:8] + [a[4], a[8]] for a in atoms]
dt, t = .05, 0.
dumps, thermo, restart = [], 0, 0

def xyz(path, chosen, time, is_restart=False, positions_only=False):
    schema = 'species:S:1:pos:R:3'
    if not positions_only:
        schema += ':mass:R:1:vel:R:3:group:I:1' if is_restart else (
            ':mass:R:1:vel:R:3:forces:R:3:energy_atom:R:1:virial:R:9:group:I:1:unwrapped_position:R:3')
    meta = 'pbc="T T T" Lattice="' + box + '" Properties=' + schema
    if not is_restart:
        meta += ' Time=%.8f energy=0 virial="0 0 0 0 0 0 0 0 0" stress="0 0 0 0 0 0 0 0 0"' % time
    with open(path, 'w' if is_restart else 'a') as out:
        out.write(str(len(chosen)) + '\n' + meta + '\n')
        for a in chosen:
            mass, group = a[7], a[8]
            row = a[:4]
            if not positions_only:
                row += [mass] + ['0'] * 3
                if not is_restart:
                    row += ['0'] * 13
                row += [group]
                if not is_restart:
                    row += a[1:4]
            out.write(' '.join(row) + '\n')

for line in Path('run.in').read_text().splitlines():
    p = line.split()
    if not p:
        continue
    if p[0] == 'replicate':
        factor = int(p[1]) * int(p[2]) * int(p[3])
        atoms *= factor
    elif p[0] == 'time_step':
        dt = float(p[1])
    elif p[0] == 'dump_xyz':
        dumps.append(p)
    elif p[0] == 'dump_thermo':
        thermo = int(p[1])
    elif p[0] == 'dump_restart':
        restart = int(p[1])
    elif p[0] == 'run':
        steps = int(p[1])
        for step in range(1, steps + 1):
            t += dt
            if thermo and step % thermo == 0:
                with open('thermo.out', 'a') as out:
                    out.write(' '.join(['0'] * 9) + ' ' + box + '\n')
            for dump in dumps:
                if step % int(dump[1]) == 0:
                    chosen = [a for a in atoms if a[8] == '1'] if 'group' in dump else atoms
                    xyz(dump[2], chosen, t, positions_only=len(dump) == 3)
            if restart and step % restart == 0:
                xyz('restart.xyz', atoms, t, is_restart=True)
        print('Run %d steps.' % steps)
        elapsed = .02 if partitions == 3 else .01
        layout = '1 GPU'
        if partitions > 1:
            layout = f'{gpus} GPUs' if gpus > 1 else f'1 GPU, {partitions} logical partitions'
            layout += ' along x'
        print(REPORT.format(atoms=len(atoms), steps=steps, layout=layout, elapsed=elapsed,
                            ms=elapsed * 1000 / steps, rate=len(atoms) * steps / elapsed,
                            speed=dt * steps * .0864 / elapsed))
        dumps, thermo, restart = [], 0, 0
print('Finished running GPUMD.')
'''


def assess(function, *args):
    try:
        checks.require_metrics(function(*args))
        return 'PASS', ''
    except checks.CheckError as error:
        return 'FAIL', str(error)
    except OSError as error:
        return 'ERROR', str(error)


class ToolTests(unittest.TestCase):
    def test_partition_frame_contract(self):
        frame = dict(n=2, meta={'lattice': '8 0 0 0 8 0 0 0 8'},
                     schema={'id': ('I', 1), 'force': ('R', 3)},
                     data={'id': [1, 2], 'force': [1., 0., 0., -1., 0., 0.]})
        for delta, expected in ((1e-12, 0), (1., 1)):
            data = dict(frame['data'], force=[1. + delta, 0., 0., -1., 0., 0.])
            metrics = checks.compare_frame(frame, dict(frame, data=data), 'pair', (1e-6, 0))
            self.assertEqual(metrics['pair:force']['exceedances'], expected)
        with self.assertRaises(checks.CheckError):
            data = dict(frame['data'], id=[2, 1])
            checks.compare_frame(frame, dict(frame, data=data), 'pair', (1e-6, 0))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tiny = {'box': [[30, 0, 0], [0, 30, 0], [0, 0, 30]], 'pbc': [True] * 3,
                     'atoms': [['Cu', [1, 2, 3], [0, 0, 0], 63.546],
                               ['Cu', [5, 6, 7], [0, 0, 0], 63.546001]]}

    def xyz(self, text):
        path = self.root / 'sample.xyz'
        path.write_text(text)
        return path

    def executable(self, name):
        path = self.root / name
        path.write_text('#!' + sys.executable + '\n' + EMULATOR + '\n' * len(name))
        path.chmod(0o755)
        return path

    def sample(self):
        directory = self.root / 'sample'
        directory.mkdir()
        cases.write_state(directory / 'model.xyz', self.tiny)
        text, spec = cases.correctness('axis_x')
        (directory / 'run.in').write_text(text)
        subprocess.run([str(self.executable('emulator'))], cwd=directory, check=True,
                       stdout=subprocess.DEVNULL, env=runner.environment('cuda', ['0'], 'single', 1))
        return directory, cases.only_frame(directory / 'model.xyz'), spec

    def rewrite_xyz(self, path, change):
        frames = list(checks.frames(path))
        change(frames)
        with path.open('w') as stream:
            for frame in frames:
                stream.write(str(frame['n']) + '\n' + ' '.join(
                    '{}="{}"'.format(k, v) for k, v in frame['meta'].items()) + '\n')
                for i in range(frame['n']):
                    values = [str(frame['data'][k][i * width + j])
                              for k, (_, width) in frame['schema'].items() for j in range(width)]
                    stream.write(' '.join(values) + '\n')

    def test_fixed_case_and_performance_contract(self):
        self.assertEqual(len(set(cases.NAMES)), 18)
        self.assertEqual(sum(name.startswith('energy_') for name in cases.NAMES), 2)
        self.assertIn('water', cases.NAMES)
        for name in cases.NAMES:
            text, spec = cases.correctness(name)
            self.assertLessEqual(sum(spec['steps']) * spec['executions'], 100)
            self.assertEqual([int(x) for x in re.findall(r'^run (\d+)$', text, re.M)], spec['steps'])
        self.assertEqual((cases.WARMUP, cases.STEPS, cases.REPEATS), (10, 100, 3))
        self.assertEqual(9216 * math.prod(cases.PERFORMANCE['solid']), 1105920)
        self.assertEqual(63 * math.prod(cases.PERFORMANCE['water']), 1102248)
        for phase in cases.PERFORMANCE:
            text = cases.performance(phase)
            self.assertEqual(re.findall(r'^run (\d+)$', text, re.M), ['10', '100'])
            self.assertNotIn('dump_xyz', text)
            self.assertTrue(text.endswith('dump_thermo 100\nrun 100\n'))

    def test_numerical_bounds_are_preserved(self):
        self.assertEqual(checks.TOLERANCES, {
            'pos': (2e-5, 0), 'unwrapped_position': (2e-5, 0), 'vel': (2e-5, 0),
            'force': (5e-4, 2e-5), 'potential': (5e-5, 0), 'virial': (.002, 2e-5),
            'box': (1e-6, 0), 'temperature': (.003, 2e-5), 'pressure': (.003, 2e-5),
            'energy_solid': (5e-4, 0), 'energy_water': (.002, 0)})

    def test_water_composition_geometry_and_atom_identity(self):
        water = cases.water(runner.REPO)
        self.assertEqual(len(water['atoms']), 6048)
        self.assertEqual(sum(a[0] == 'H' for a in water['atoms']), 4032)
        self.assertEqual(len(set(a[3] for a in water['atoms'])), 6048)
        self.assertGreaterEqual(int(water['box'][0][0] / 3.5) // 3, 8)
        for d in range(3):
            self.assertAlmostEqual(math.fsum(a[3] * a[2][d] for a in water['atoms']), 0, places=10)
        for axis in range(3):
            crystal = cases.crystal(axis=axis)
            self.assertEqual(len(crystal['atoms']), 9216)
            self.assertGreaterEqual(int(crystal['box'][axis][axis] / 3.5) // 3, 8)

    def test_xyz_aliases_and_malformed_records(self):
        frame = cases.only_frame(self.xyz('1\nProperties=forces:R:3:energy_atom:R:1:group:I:1\n1 2 3 4 0\n'))
        self.assertEqual(list(frame['data']['force']), [1, 2, 3])
        self.assertEqual(list(frame['data']['potential']), [4])
        bad = ['1\nProperties=pos:R:3\n' + row + '\n'
               for row in ('1 2', '1 2 3 4', '1 2 nan', '1 2 inf', '1 2 1e999')]
        bad += ['1\nProperties=group:I:1\n0.5\n', '1\nProperties=pos:R:1:pos:R:1\n1 2\n',
                '1\nProperties=pos:R:bad\n1\n', '2\nProperties=pos:R:1\n1\n']
        for text in bad:
            with self.subTest(text=text), self.assertRaises(checks.CheckError):
                list(checks.frames(self.xyz(text)))
        with self.assertRaises(checks.CheckError):
            cases.only_frame(self.xyz('1\nProperties=pos:R:1\n1\n' * 2))

    def test_thermo_shape_count_and_finite_values(self):
        path = self.root / 'thermo.out'
        row = ' '.join(['1'] * 18) + '\n'
        path.write_text('# format_version 1\n' + row)
        self.assertEqual(len(checks.thermo_rows(path, 1)), 1)
        for text in ('', row + row, ' '.join(['1'] * 17), row.replace('1', 'nan', 1)):
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(checks.CheckError):
                checks.thermo_rows(path, 1)

    def test_metric_uses_absolute_and_relative_bounds(self):
        result = checks.metric([1, 2.1, -3.2], [1, 2, -3], .05)
        self.assertEqual(result['exceedances'], 2)
        self.assertAlmostEqual(result['max_abs'], .2)
        self.assertAlmostEqual(result['rms'], math.sqrt(.05 / 3))
        self.assertEqual(checks.metric([102], [100], .5, .02)['exceedances'], 0)
        for left, right in (([], []), ([1], [1, 2]), ([float('nan')], [0])):
            with self.assertRaises(checks.CheckError):
                checks.metric(left, right, 1)

    def test_independent_output_checks_and_missing_files(self):
        directory, initial, spec = self.sample()
        self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'PASS')
        for name in ('state.xyz', 'selected.xyz', 'restart.xyz', 'thermo.out'):
            path = directory / name
            data = path.read_bytes()
            path.unlink()
            self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'ERROR')
            path.write_bytes(data)

    def test_wrong_identity_group_time_and_frame_count_fail(self):
        directory, initial, spec = self.sample()
        path = directory / 'state.xyz'
        original = path.read_bytes()
        def corrupt(frames):
            if key == 'mass':
                frames[0]['data'][key].reverse()
            elif key in ('time', 'energy'):
                frames[0]['meta'][key] = '9'
            elif key == 'missing':
                frames.pop()
            else:
                frames[0]['data'][key][0] = 1

        for key in ('mass', 'group', 'time', 'missing', 'potential', 'virial', 'energy'):
            path.write_bytes(original)
            self.rewrite_xyz(path, corrupt)
            self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'FAIL')
        path.write_bytes(original)
        key = 'pos'
        self.rewrite_xyz(directory / 'selected.xyz', corrupt)
        self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'FAIL')

    def test_berendsen_kinetic_energy_is_sampled_before_rescaling(self):
        directory, initial, _ = self.sample()
        def velocities(frames):
            for frame in frames:
                for i, mass in enumerate(frame['data']['mass']):
                    frame['data']['vel'][3 * i] = math.sqrt(3 * 8.617343e-5 * 201 / mass) / 10.18051
        for name in ('state.xyz', 'selected.xyz', 'restart.xyz'):
            self.rewrite_xyz(directory / name, velocities)
        row = [200, 3 * 8.617343e-5 * 200] + [0] * 7 + [x for r in self.tiny['box'] for x in r]
        (directory / 'thermo.out').write_text((' '.join(map(str, row)) + '\n') * 2)
        _, spec = cases.correctness('nvt')
        self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'PASS')
        row[:2] = [201, 3 * 8.617343e-5 * 201]
        (directory / 'thermo.out').write_text((' '.join(map(str, row)) + '\n') * 2)
        self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'FAIL')

    def test_nve_drift_is_normalized_per_atom(self):
        initial = {'n': 2}
        _, spec = cases.correctness('energy_solid')
        path = self.root / 'thermo.out'
        def write_energy(total_drift):
            rows = [[0, 0, total_drift * i / 9] + [0] * 15 for i in range(10)]
            path.write_text('\n'.join(' '.join(map(str, row)) for row in rows) + '\n')
        write_energy(.0008)
        self.assertEqual(assess(checks.check_run, self.root, initial, spec)[0], 'PASS')
        write_energy(.0012)
        self.assertEqual(assess(checks.check_run, self.root, initial, spec)[0], 'FAIL')

    def test_performance_uses_measured_run_and_atom_normalization(self):
        path = self.root / 'thermo.out'
        path.write_text(' '.join(['0'] * 18) + '\n')
        sample = ([999, 2000], [.1, .5])
        self.assertEqual(performance.performance_rate(self.root, sample, 10), 2000)
        rounded = ([999, 1.0279e7], [.1, 1.0758e1])
        self.assertEqual(performance.performance_rate(self.root, rounded, 1105920), 1.0279e7)
        with self.assertRaises(checks.CheckError):
            performance.performance_rate(self.root, sample, 11)
        path.unlink()
        with self.assertRaises(OSError):
            performance.performance_rate(self.root, sample, 10)
        a, acv = performance.rate_stats([80, 100, 120])
        b, bcv = performance.rate_stats([30, 50, 70])
        self.assertEqual((a, b, acv, bcv, b / a), (100, 50, 20, 40, .5))
        for rates in ([1, 2], [1, 2, float('nan')], [1, 2, 0]):
            with self.assertRaises(checks.CheckError):
                performance.rate_stats(rates)

    def test_list_without_hardware(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '', 'GPUMD': 'a', 'GPUMD_COMMAND': 'b'}):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(['--list']), 0)
            self.assertIn('geometry_exchange', output.getvalue())

    def test_geometry_exchange(self):
        for p in range(2, 9):
            initial = cases.only_frame(self.xyz(cli.geometry.exchange(p)))
            length = checks.lattice(initial)[0]
            states = []
            data = initial['data']
            for step in range(1, 5):
                u = [x + step * .25 * v for x, v in zip(data['pos'], data['vel'])]
                pos = [x if i % 3 else x % length for i, x in enumerate(u)]
                states.append({'data': {'pos': pos, 'unwrapped_position': u}})
            streams = [iter([initial]), iter(states), iter([initial]), iter(states)]
            with patch.object(cli.geometry, 'frames', side_effect=streams), \
                    patch.object(cli.geometry, 'check_cmass'):
                cli.geometry.verify_migration(0, self.root, p)
                states[1]['data']['unwrapped_position'][0] -= length
                with self.assertRaises(checks.CheckError):
                    cli.geometry.verify_migration(0, self.root, p)

    def test_partition_dispatch(self):
        catalogue = cli.catalogue()
        for name in ('overflow_radial', 'overflow_angular', 'qnep3_overflow', 'qnep3_vdw_overflow'):
            self.assertEqual(catalogue[name].spec.get('neighbor_limit'), 1, name)
        for reason, names in (
                ('dftd3.', ('d3_bj', 'd3_zero', 'd3_box_limit', 'qnep_d3')),
                ('kspace ewald.', ('qnep3_ewald', 'nep_vdw_ewald', 'qnep3_vdw_ewald')),
                ('molecular Ewald.', ('molecular_ewald',)),
                ('compute_gkma.', ('gkma', 'gkma_signed', 'gkma_signed_range')),
                ('compute_hnema.', ('hnema', 'hnema_range')),
                ('structure cutoff.', ('selected_structure', 'wide_rdf', 'npt_ber_wide', 'npt_scr_wide')),
                ('correct_velocity.', ('global_correct', 'dispatch_group_correct')),
                ('velocity_ramp.', ('box', 'ramp_correct')),
                ('add_random_force.', ('dispatch_random',)),
                ('enhanced_sampling.', ('enhanced_sampling',)),
                ('ensemble ti_liquid.', ('ti_liquid', 'ti_liquid_outer', 'ti_liquid_local', 'ti_liquid_wide')),
                ('potential meam.', ('meam',)),
                ('potential nep_ilp.', ('ilp_nep',)),
                ('potential tersoff_ilp.', ('ilp_tersoff',)),
                ('potential sw_ilp.', ('ilp_sw',)),
                ('sparse molecular grid.', ('molecular_sparse',)),
                ('plumed.', ('plumed_classical', 'plumed_snapshot'))):
            for name in names:
                case = catalogue[name]
                self.assertEqual((case.kind, case.reason), ('fallback', reason), name)
        for name in ('molecular_chain', 'molecular_migration', 'molecular_pppm', 'spin_zbl', 'pppm_slab', 'qnep_mixed',
                     'qnep3_pppm', 'nep_vdw_pppm', 'qnep3_vdw_pppm', 'spin_nvt_lan_glsd',
                     'sd_migration', 'structure', 'npt_ber_structure', 'npt_scr_structure', 'history_widths'):
            self.assertEqual(catalogue[name].kind, 'distributed', name)

    def test_partition_neighborhoods(self):
        catalogue = cli.catalogue(2)
        for name in ('molecular_chain', 'molecular_sparse', 'molecular_migration', 'molecular_pppm_migration'):
            frame = cases.only_frame(self.xyz(catalogue[name].files['model.xyz']))
            cells = math.prod(math.floor(length / 3.000001) for length in checks.lattice(frame)[::4])
            self.assertEqual(cells > 1048576, name == 'molecular_sparse')
            if name.endswith('_migration'):
                self.assertGreater(min(frame['data']['vel'][::3]) * .025 * 3, .5)
        self.assertIn('zbl 1 6', catalogue['spin_zbl'].files['nep.txt'])

    def test_partition_interfaces(self):
        for p in range(2, 9):
            for spin in (False, True):
                text = cli.long_range.interfaces(p, spin=spin, spin_velocity=spin)
                initial = cases.only_frame(self.xyz(text))
                data = initial['data']
                after = [x + .05 * v for x, v in zip(data['pos'], data['vel'])]
                frame = {'data': {'unwrapped_position': after}}
                checks.check_crossings(initial, frame, p, 'x')
                i = data['pos'].index(max(data['pos']))
                after[i] = data['pos'][i]
                with self.assertRaises(checks.CheckError):
                    checks.check_crossings(initial, frame, p, 'x')
            invalid = cases.only_frame(self.xyz(cli.long_range.interfaces(p, gap=False)))
            x, z = (invalid['data']['pos'][d::3] for d in (0, 2))
            lx, ly, lz = checks.lattice(invalid)[::4]
            bins = int(lx / 3.5)
            self.assertLess(lz - max(z) + min(z), 6)
            for k in range(p):
                left, right = k * bins // p, (k + 1) * bins // p
                local = [b for a, b in zip(x, z) if left <= a * bins / lx < right]
                self.assertGreater(lz - max(local) + min(local), 6)

    def test_advanced_interfaces(self):
        for p in cases.ALL:
            catalogue = {c.name: c for c in cli.advanced.cases(runner.REPO, p)}
            for name, cutoff in (('fcp_sixth', 3), ('molecular_pppm', 5), ('reaxff_qeq', 5),
                                 ('reaxff_outer', 1.75)):
                case = catalogue[name]
                frame = cases.only_frame(self.xyz(case.files['model.xyz']))
                length = checks.lattice(frame)[0]
                self.assertEqual(math.floor(2 * length / (cutoff + 1)), 10 * p)
                x, vx = (frame['data'][key][::3] for key in ('pos', 'vel'))
                crossings = {math.floor(a * p / length) for a, v in zip(x, vx)
                             if math.floor(a * p / length) != math.floor((a + .175 * v) * p / length)}
                self.assertEqual(crossings, set(range(p)))
                if name == 'reaxff_outer':
                    self.assertGreater(x[3], 2 * length / (10 * p))
                    self.assertLess(x[3], 4 * length / (10 * p))
            frame = cases.only_frame(self.xyz(catalogue['reaxff_empty'].files['model.xyz']))
            self.assertGreater(min(frame['data']['pos'][::3]), checks.lattice(frame)[0] * (1 - 1 / p))
            if p == 2:
                frame = cases.only_frame(self.xyz(catalogue['reaxff_multiblock'].files['model.xyz']))
                half = checks.lattice(frame)[0] / 2
                count = sum(x < half for x in frame['data']['pos'][::3])
                self.assertGreater(min(count, frame['n'] - count), 128)

    def test_qeq_stationarity(self):
        q = 4 / (60 - (332.06371 / 23.060549) / 2**(1 / 3))
        data = dict(species=['O', 'H'], pos=[.5, 1, 1, 9.5, 1, 1], charge=[-q, q])
        frame = dict(data=data, meta={'lattice': '10 0 0 0 10 0 0 0 10'})
        cli.advanced.check_qeq(frame, 2)
        for invalid in ([q, -q], [0, 0], [-q, q + .001]):
            data['charge'] = invalid
            with self.assertRaises(checks.CheckError):
                cli.advanced.check_qeq(frame, 2)

    def test_charge_checks(self):
        tensor = [1, 2, -3, 0, 1, 4, 2, 0, 1]
        data = dict(charge=[1, -1], bec=tensor + [-v for v in tensor], vel=[1, 2, 3, 1, 1, 2])
        frame = dict(n=2, data=data, meta={'time': '.5'})
        cli.long_range.verify_fields(frame, 2, 'x', False)
        (self.root / 'dpdt.out').write_text('.5 -1 5 1 -.5 2.5 .5\n')
        cli.long_range.verify_dpdt(self.root, [frame])
        for key in ('charge', 'bec'):
            data[key][0] += .1
            with self.assertRaises(checks.CheckError):
                cli.long_range.verify_fields(frame, 2, 'x', False)
            data[key][0] -= .1
        data['vel'][0] = 0
        with self.assertRaises(checks.CheckError):
            cli.long_range.verify_dpdt(self.root, [frame])

    def test_spin_checks(self):
        initial = {'data': dict(species=['Fe', 'Ge'], spin=[1, 0, 0, 1, 0, 0])}
        data = dict(spin=[0, 1, 0, 0, 0, 0], mforce=[1, 0, 0, 0, 0, 0])
        frames = initial, [{'data': data}]
        with patch.object(cli.spin, 'check_trajectory', return_value=frames):
            args = ('sib', 'x', False, False, False, self.root, 2)
            cli.spin.verify_spin(*args)
            for i in (0, 3):
                data['spin'][i] = .01
                with self.assertRaises(checks.CheckError):
                    cli.spin.verify_spin(*args)
                data['spin'][i] = 0

    def test_device_isolation(self):
        with patch.dict(os.environ, {'GPUMD_ZHEYONG_PARTITIONS': '8', 'CUDA_VISIBLE_DEVICES': '3,1,7',
                                     'HIP_VISIBLE_DEVICES': 'GPU-a,GPU-b', 'ROCR_VISIBLE_DEVICES': '2,5'}):
            selected = runner.devices('cuda', None)
            logical = runner.environment('cuda', selected, 'logical', 4)
            self.assertEqual(logical['CUDA_VISIBLE_DEVICES'], '3')
            self.assertEqual(logical['GPUMD_ZHEYONG_PARTITIONS'], '4')
            self.assertNotIn('HIP_VISIBLE_DEVICES', logical)
            physical = runner.environment('cuda', selected, 'physical', 2)
            self.assertEqual(physical['CUDA_VISIBLE_DEVICES'], '3,1')
            self.assertNotIn('GPUMD_ZHEYONG_PARTITIONS', physical)
            hip = runner.environment('hip', runner.devices('hip', None), 'physical', 2)
            self.assertEqual(hip['ROCR_VISIBLE_DEVICES'], '2,5')
            self.assertEqual(hip['HIP_VISIBLE_DEVICES'], 'GPU-a,GPU-b')
            self.assertNotIn('CUDA_VISIBLE_DEVICES', hip)
            for device in ('', ' ', '0,,2', '1,1', '0,00', '-1', 'foo', '0,1,2,3,4,5,6,7,8'):
                with self.assertRaises(checks.CheckError):
                    runner.devices('cuda', device)

    def test_dispatch_and_peer_logs(self):
        case = Case('positive', 'partition', {'run.in': 'run 5\n'})
        table = REPORT.format(atoms=10, steps=5, layout='1 GPU', elapsed=.01,
                              ms=2, rate=5000, speed=4.32)
        end = 'Run 5 steps.\n' + table + 'Finished running GPUMD.\n'
        physical = end.replace('1 GPU', '2 GPUs along x')
        logical = end.replace('1 GPU', '1 GPU, 2 logical partitions along x')
        single = 'DEBUG is on:\nnumber of GPUs = 1\n'
        two = 'DEBUG is on:\nnumber of GPUs = 2\n'
        axis = 'GPU partitions along x = 2.\n'
        peers = 'GPU-0 can access GPU-1.\nGPU-1 cannot access GPU-0.\n'
        fallback = 'Using GPU 0 only: mc.\n'
        normal = two + axis + peers + physical
        info = runner.validate_log(case, 'physical', 2, 0, normal, 'cuda')
        self.assertEqual(len(info['peers']), 2)
        runner.validate_log(case, 'logical', 2, 0, single + axis + logical, 'cuda')
        for bad in (normal.replace('is on:', 'is off:'), normal.replace('x =', 'z ='), normal.replace('x = 2', 'x = 3'), normal + peers,
                    two + axis + physical, two + fallback + end, normal + fallback,
                    single + axis + peers + physical, two + axis + peers + logical,
                    normal.replace('5 steps', '2 steps'), normal.replace('5.0000e+03', 'nan'),
                    normal.replace('Finished running GPUMD.', ''), normal + 'CUDA Error'):
            with self.assertRaises(checks.CheckError):
                runner.validate_log(case, 'physical', 2, 0, bad, 'cuda')
        case.spec['atoms'] = 10
        with self.assertRaises(checks.CheckError):
            runner.validate_log(case, 'physical', 2, 0, normal.replace('10 atoms', '9 atoms'), 'cuda')
        case.kind, case.reason = 'fallback', 'mc.'
        runner.validate_log(case, 'physical', 2, 0, two + fallback + end, 'cuda')
        runner.validate_log(case, 'single', 1, 0, single + end, 'cuda')
        for bad in (two + end, normal, two + fallback * 2 + end, two + fallback.replace('mc', 'spin') + end):
            with self.assertRaises(checks.CheckError):
                runner.validate_log(case, 'physical', 2, 0, bad, 'cuda')
        case.kind, case.reason = 'reject', 'partition direction'
        runner.validate_log(case, 'logical', 2, 1, single + 'Input Error: partition direction', 'cuda')
        for status, log in ((2, 'Input Error: partition direction'), (1, 'partition direction\nInput Error: x'),
                            (1, 'Input Error: partition direction\nInput Error: y')):
            with self.assertRaises(checks.CheckError):
                runner.validate_log(case, 'logical', 2, status, single + log, 'cuda')
        case.spec['neighbor_limit'] = 1
        for key, name in (('radial', 'qnep3_overflow'), ('angular', 'qnep3_vdw_overflow')):
            case.name = name
            case.reason = f'NEP {key} neighbor count for atom'
            error = ('Partition 1, local index.\nInput Error:\n'
                     f'Error text: {case.reason} 1312 is 28, exceeding the model limit of 1.')
            runner.validate_log(case, 'logical', 2, 1, single + axis + error, 'cuda')
            runner.validate_log(case, 'physical', 2, 1, two + axis + peers + error, 'cuda')
            for bad in (error, fallback + error, axis + fallback + error, axis * 2 + error,
                        axis + error.split('\n', 1)[1], axis + error.replace('Partition 1', 'Partition 2'),
                        axis + error.replace('of 1', 'of 2'),
                        axis + error.replace(key, 'other'), axis + error.replace('28', '1'),
                        axis + 'CUDA Error:\nError code: 715', axis + error + 'CUDA Error'):
                with self.assertRaises(checks.CheckError):
                    runner.validate_log(case, 'logical', 2, 1, single + bad, 'cuda')

    def test_catalogue_and_selection(self):
        base = cli.catalogue()
        self.assertTrue(set(cases.NAMES) <= base.keys())
        self.assertTrue(len(base) >= 150)
        for key, case in base.items():
            self.assertTrue({'model.xyz', 'run.in'} <= case.files.keys(), key)
            for value in case.files.values():
                if isinstance(value, Path):
                    self.assertTrue(value.is_file(), str(value))
            if case.kind == 'distributed':
                self.assertTrue(case.outputs)
                self.assertTrue(set(checks.sample_counts(case)) <= set(case.outputs))
                model = case.files['model.xyz']
                text = model.read_text() if isinstance(model, Path) else model
                header = text.split('\n', 2)[1]
                pbc = re.search(r'pbc="([^"]+)"', header, re.I)
                if pbc:
                    self.assertEqual(pbc[1].upper().split()['xyz'.index(case.axis)], 'T', key)
        a = cli.arguments(['--mode', 'full', '--execution', 'both', '--devices', '7,3'])
        skip = []
        tasks = cli.plan(a, base, cli.execution_modes(a), skip)
        self.assertEqual(set(tasks), set(range(1, 9)))
        self.assertEqual(tasks[2]['nvt_nhc'], ['physical'])
        self.assertEqual(tasks[3]['nvt_nhc'], ['logical'])
        self.assertEqual(tasks[2]['geometry_exchange'], ['logical', 'physical'])
        self.assertEqual(tasks[2]['non_integer'], ['logical'])
        self.assertTrue(all('physical' not in modes for p, table in tasks.items() if p != 2
                            for modes in table.values()))
        a.case, a.partitions = 'average', [2]
        self.assertEqual(set(cli.plan(a, base, ['physical'], [])[2]), {'sum', 'average'})
        a.partitions = [4]
        with self.assertRaises(checks.CheckError):
            cli.execution_modes(a)
        a.partitions = []
        a.devices = ['7']
        with self.assertRaises(checks.CheckError):
            cli.execution_modes(a)
        a.execution = 'physical'
        with self.assertRaises(checks.CheckError):
            cli.execution_modes(a)

    def test_wrong_stress_and_bad_numeric_output(self):
        directory, initial, spec = self.sample()
        for name in ('state.xyz', 'selected.xyz'):
            path = directory / name
            path.write_text(path.read_text().replace('stress="0 ', 'stress="1 '))
        self.assertEqual(assess(checks.check_run, directory, initial, spec)[0], 'FAIL')
        left, right = self.root / 'a', self.root / 'b'
        right.write_text('a 1.0\n')
        for value in ('a nan', 'a +inf', 'a 1.1', 'b 1', 'a 1 1'):
            left.write_text(value + '\n')
            with self.assertRaises(checks.CheckError):
                checks.require_metrics(checks.compare_text(left, right, (1e-5, 0)))

    def test_split_restart(self):
        text, spec = cases.correctness('restart')
        spec['split'] = text.split('ensemble')[0] + cases.segment(5, 5)
        case = Case('restart', 'nep89', {'model.xyz': cases.state_text(self.tiny), 'run.in': text},
                    spec=spec)
        args = cli.arguments(['--single', str(self.executable('single')), '--devices', '0,1'])
        with contextlib.redirect_stdout(io.StringIO()):
            run = runner.Runner(self.root, args, ['physical'], {'executables': {}})
            run.compare(case, 'physical', 2, {})
        path = self.root / 'restart/physical-2'
        self.assertEqual((path / 'prefix/restart.xyz').read_bytes(),
                         (path / 'continuation/model.xyz').read_bytes())

    def test_partition_selection(self):
        for execution, partitions in (('physical', '1'), ('logical', '2,2'), ('logical', '0'),
                                      ('physical', '3'), ('logical', '9'), ('logical', '')):
            with self.assertRaises(checks.CheckError):
                args = cli.arguments(['--single', 'gpumd', '--mode', 'performance', '--execution', execution,
                                      '--devices', '7,3', '--partitions', partitions])
                cli.benchmark_targets(args, cli.execution_modes(args))
        args = cli.arguments(['--single', 'gpumd', '--mode', 'performance', '--execution', 'both',
                              '--devices', '0,1,2,3,4,5,6,7'])
        targets = cli.benchmark_targets(args, cli.execution_modes(args))
        self.assertEqual([p for kind, p in targets if kind == 'physical'], list(range(2, 9)))

    def test_device_memory(self):
        with patch.object(performance.shutil, 'which', return_value='/bin/nvidia-smi'):
            memory = performance.DeviceMemory('cuda', 2)
            self.assertEqual(performance.DeviceMemory('hip', 1).result()['status'], 'UNAVAILABLE')
        memory.update(12, '13, GPU-a, 2500\n12, GPU-a, 400')
        self.assertEqual(memory.result()['status'], 'UNAVAILABLE')
        memory.update(12, '12, GPU-a, 300\n12, GPU-b, 700')
        result = memory.result()
        self.assertEqual(result['status'], 'SAMPLED')
        self.assertEqual(result['peak_mib'], {'GPU-a': 400, 'GPU-b': 700})
        self.assertEqual(result['samples'], 2)
        for text in ('12, GPU-a, [N/A]', '12, GPU-a, 1\n12, GPU-a, 2', '12, [N/A], 42'):
            with self.assertRaises(ValueError):
                memory.update(12, text)

    def test_failed_preflight_prevents_benchmark(self):
        path = self.root / 'performance.json'
        args = ['--mode', 'performance', '--phase', 'solid', '--devices', '4,2', '--execution', 'physical',
                '--single', str(self.executable('single')), '--work-dir', str(self.root), '--report', str(path)]
        with patch.dict(os.environ, {'NEP_TEST_EMULATOR_FAIL': '1'}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 1)
        report = json.loads(path.read_text())
        self.assertEqual(report['summary']['FAIL'], 1)
        self.assertEqual(report['performance_summary'], dict(planned=6, PASS=0, FAIL=0, NOT_RUN=6))
        self.assertFalse(report['performance'])

    @patch.object(performance.shutil, 'which', return_value=None)
    def test_performance_physical_and_logical(self, which):
        args = cli.arguments(['--single', str(self.executable('single')), '--devices', '0,1,2',
                              '--zheyong', str(self.executable('logical'))])
        report = {'executables': {}, 'performance': []}
        case = Case('solid', 'performance',
                    {'model.xyz': cases.state_text(self.tiny), 'run.in': cases.performance('solid')})
        atoms = 2 * math.prod(cases.PERFORMANCE['solid'])
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(performance, 'benchmark', return_value=(case, atoms)):
            run = runner.Runner(self.root, args, ['logical', 'physical'], report)
            performance.run(run, [('logical', 3), ('physical', 3)], ['solid'])
        single, logical, physical = report['performance'][0]['results']
        self.assertEqual(single['ratio'], 1)
        self.assertNotIn('efficiency', logical)
        self.assertEqual(physical['efficiency'], 1 / 6)
        self.assertEqual(logical['samples'], physical['samples'])
        self.assertEqual(physical['speedup'], .5)
        self.assertEqual(physical['peer_access'], ['cannot'])
        self.assertEqual(logical['peer_access'], [])
        self.assertEqual(report['performance_summary'], dict(planned=9, PASS=9, FAIL=0, NOT_RUN=0))
        for row in (single, logical, physical):
            self.assertIsNone(row['peak_mib'])
            self.assertTrue(all(m['status'] == 'UNAVAILABLE' for m in row['memory']))

    def test_performance_failure_retains_counts(self):
        args = cli.arguments(['--single', str(self.executable('single')), '--devices', '0,1'])
        report = {'executables': {}, 'performance': []}
        case = Case('solid', 'performance', {'model.xyz': cases.state_text(self.tiny),
                                             'run.in': cases.performance('solid')})
        with contextlib.redirect_stdout(io.StringIO()), patch.object(performance.shutil, 'which', return_value=None), \
                patch.object(performance, 'benchmark', return_value=(case, 999)):
            run = runner.Runner(self.root, args, ['physical'], report)
            with self.assertRaises(checks.CheckError):
                performance.run(run, [('physical', 2)], ['solid'])
        self.assertEqual(report['performance_summary'], dict(planned=6, PASS=0, FAIL=1, NOT_RUN=5))
        self.assertIn('error', report['performance'][0]['results'][0])

    def test_runner_reference_reuse_report_and_cleanup(self):
        text, spec = cases.correctness('axis_x')
        files = {'model.xyz': cases.state_text(self.tiny), 'run.in': text}
        case = Case('axis_x', 'nep89', files, ('state.xyz', 'restart.xyz', 'thermo.out', 'selected.xyz'),
                    (2, 3), spec=spec, repeat=True)
        args = ['--mode', 'full', '--execution', 'both', '--devices', '2,3,4',
                '--single', str(self.executable('single')), '--zheyong', str(self.executable('zheyong')),
                '--work-dir', str(self.root), '--report', str(self.root / 'report.json')]
        with patch.object(cli, 'catalogue', return_value={'axis_x': case}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
            report = json.loads((self.root / 'report.json').read_text())
            self.assertEqual(report['summary']['PASS'], 4)
            self.assertEqual(len({row['reference'] for row in report['checks']}), 1)
            self.assertEqual(list(self.root.glob('gpumd-partitions-*')), [])
            with patch.dict(os.environ, {'NEP_TEST_EMULATOR_FAIL': '1'}):
                self.assertNotEqual(cli.main(args + ['--fail-fast']), 0)
            report = json.loads((self.root / 'report.json').read_text())
            self.assertEqual(report['summary']['NOT_RUN'], 3)
            self.assertTrue(list(self.root.glob('gpumd-partitions-*/axis_x/*/run.log')))


if __name__ == '__main__':
    unittest.main()
