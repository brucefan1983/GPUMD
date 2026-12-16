#!/usr/bin/env python3
"""GPU runtime checks for group-selected Zeeman coupling; standard library only."""
import json
import math
import tempfile
from pathlib import Path
import spin_runtime_helpers as runtime

CB = 5.7883818060e-5
FIELD = [12.0, -7.0, 31.0]

def grouped(model):
    lines = model.splitlines()
    lines[1] = lines[1].replace('spin:R:3', 'spin:R:3:group:I:2')
    for i in range(2, len(lines)):
        lines[i] += f' 0 {(i-2)%2}'
    return '\n'.join(lines)+'\n'

def frame(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    values = [[float(x) for x in line.split()[1:]] for line in lines[-n:]]
    assert all(math.isfinite(x) for row in values for x in row)
    return values

def check_response(baseline, applied, selected):
    assert len(baseline) == len(applied) == 4
    for i, (before, after) in enumerate(zip(baseline, applied)):
        h = [CB*b if i in selected else 0.0 for b in FIELD]
        for k in range(3):
            assert abs((after[7+k]-before[7+k])-h[k]) < 2e-12, (i, k)
        expected = -sum(before[4+k]*h[k] for k in range(3))
        assert abs(after[10]-before[10]-expected) < 2e-12, i

def main():
    original_run = runtime.run_case
    with tempfile.TemporaryDirectory(prefix='gpumd-mfield-') as tmp:
        root = Path(tmp)
        model = grouped(runtime.base_model())
        def static(name, command, model_text=None):
            case, result = original_run(root, name,
                'potential nep.txt\n'+command+'\nensemble nve\ntime_step 0\n'
                'dump_xyz 1 state.xyz precision double mass spin mforce potential\nrun 1\n', model_text or model)
            assert result.returncode == 0, result.stdout+result.stderr
            return frame(case/'state.xyz')
        baseline = static('baseline', '')
        applied = static('field', 'add_mfield 1 1 12 -7 31')
        check_response(baseline, applied, {1, 3})
        excluded = model.splitlines()
        fields = excluded[3].split()
        fields[0] = "Ge"
        excluded[3] = " ".join(fields)
        excluded = "\n".join(excluded) + "\n"
        masked = static("excluded-off", "", excluded)
        masked_field = static("excluded-on", "add_mfield 1 1 12 -7 31", excluded)
        assert masked_field[1][4:10] == [0.0] * 6
        check_response(masked, masked_field, {3})
        (root / 'lj.txt').write_text('lj 1 Fe\n1.0 1.0 2.0\n')
        _, result = original_run(root, 'nonspin',
            'potential ../lj.txt\nadd_mfield 1 1 12 -7 31\nensemble nve\ntime_step 0\nrun 1\n', model)
        assert result.returncode != 0
        assert 'add_mfield requires a Spin potential and spin:R:3.' in result.stderr, result.stderr
        lines = runtime.base_model().splitlines()
        lines[1] = lines[1].replace(':spin:R:3', '')
        lines[2:] = [line.rsplit(maxsplit=3)[0] for line in lines[2:]]
        _, result = original_run(root, 'missing-spin',
            'potential nep.txt\nadd_mfield region 0 1 0 1 0 1 12 -7 31\nensemble nve\nrun 1\n',
            '\n'.join(lines) + '\n')
        assert result.returncode != 0
        assert 'NEP-spin requires spin:R:3 in model.xyz.' in result.stderr, result.stderr
        zero = static('zero', 'add_mfield 1 1 0 0 0')
        assert zero == baseline
        with_zero = static('with-zero', 'add_mfield 1 1 12 -7 31\nadd_mfield 0 0 0 0 0')
        assert with_zero == applied
        summed = static('summed', 'add_mfield 1 1 5 -2 10\nadd_mfield 1 1 7 -5 21')
        for left, right in zip(summed, applied):
            assert max(abs(a-b) for a, b in zip(left, right)) < 2e-12
        cancelled = static('cancelled', 'add_mfield 1 1 12 -7 31\nadd_mfield 1 1 -12 7 -31')
        for left, right in zip(cancelled, baseline):
            assert max(abs(a-b) for a, b in zip(left, right)) < 2e-12
        commands = 'potential nep.txt\n'
        for name, command in [('first', 'add_mfield 1 1 12 -7 31\n'),
                              ('second', ''), ('third', 'add_mfield 1 1 12 -7 31\n')]:
            commands += (command + 'ensemble nve\ntime_step 0\n'
                         f'dump_xyz 1 {name}.xyz precision double mass spin mforce potential\nrun 1\n')
        case, result = original_run(root, 'multiple-runs', commands, model)
        assert result.returncode == 0, result.stdout + result.stderr
        for name, expected in [('first', applied), ('second', baseline), ('third', applied)]:
            actual = frame(case / (name + '.xyz'))
            for left, right in zip(actual, expected):
                assert max(abs(a-b) for a, b in zip(left, right)) < 2e-12, name
        negative = ['add_mfield 0 0 1 2', 'add_mfield -1 0 1 2 3',
                    'add_mfield 0 99 1 2 3', 'add_mfield 0 0 nan 0 0',
                    'add_mfield 0 0 1 2 3 block 0 1 0 1 0 1']
        for i, command in enumerate(negative):
            _, result = original_run(root, f'negative{i}', 'potential nep.txt\n'+command+'\n', model)
            assert result.returncode != 0, command
        region_command = 'add_mfield region 0.25 0.75 0 1 0 1 12 -7 31'
        for scale, skew, wrap in [(20, 0, False), (20, 4, False), (40, 8, False), (20, 0, True)]:
            lines = runtime.base_model().splitlines()  # region mode needs no groups
            import re
            lines[1] = re.sub(r'Lattice="[^"]+"',
                             f'Lattice="{scale} 0 0 {skew} {scale} 0 0 0 {scale}"', lines[1])
            for i, fraction in enumerate([0.25, 0.5, 0.75, 0.875]):
                fields = lines[i+2].split()
                fields[1:4] = [str(scale*(fraction + (1 if wrap else 0)) + skew*0.25),
                               str(scale*0.25), str(scale*0.25)]
                lines[i+2] = ' '.join(fields)
            text = '\n'.join(lines)+'\n'
            tag = f'region-{scale}-{skew}-{wrap}'
            before = static(tag+'-off', '', text)
            after = static(tag+'-on', region_command, text)
            for i, (left, right) in enumerate(zip(before, after)):
                h = [CB*b if i < 2 else 0.0 for b in FIELD]
                for k in range(3):
                    assert abs(right[7+k]-left[7+k]-h[k]) < 2e-12, tag
                assert abs(right[10]-left[10]+sum(left[4+k]*h[k] for k in range(3))) < 2e-12, tag
        # A moving atom enters and then leaves the region; the field must be
        # recomputed from current positions, not cached as a fixed group.
        lines = runtime.base_model().splitlines()
        fields = lines[2].split()
        fields[4] = '2'  # vx = 2 Angstrom/fs
        lines[2] = ' '.join(fields)
        moving = '\n'.join(lines)+'\n'
        states = []
        for tag, command in [('off', ''), ('on', 'add_mfield region 0.015 0.025 0 1 0 1 12 -7 31\n')]:
            case, result = original_run(root, 'moving-'+tag,
                'potential nep.txt\n'+command+'ensemble nve\ntime_step 0.1\n'
                'dump_xyz 1 state.xyz precision double mass spin mforce potential\nrun 2\n', moving)
            assert result.returncode == 0, result.stdout+result.stderr
            rows = (case/'state.xyz').read_text().splitlines()
            states.append([[float(x) for x in rows[offset+2].split()[1:]] for offset in (0, 6)])
        assert 0.3 <= states[1][0][0] < 0.5 and states[1][1][0] >= 0.5
        for step in range(2):
            for k in range(3):
                expected = CB*FIELD[k] if step == 0 else 0.0
                assert abs(states[1][step][7+k]-states[0][step][7+k]-expected) < 2e-12
        for i, bounds in enumerate(['-0.1 1 0 1 0 1', '0 1.1 0 1 0 1',
                                     '0.5 0.5 0 1 0 1', '0 1 nan 1 0 1']):
            _, result = original_run(root, f'region-negative{i}',
                'potential nep.txt\nadd_mfield region '+bounds+' 0 0 10\n', runtime.base_model())
            assert result.returncode != 0
        print(json.dumps({'group_energy_force': 'passed', 'zero_field': 'passed',
                          'spin_type_mask': 'passed', 'model_rejections': 2,
                          'parser_negatives': len(negative)+4, 'region_boundary_skew_wrap': 'passed',
                          'region_enter_exit': 'passed', 'additive_fields': 'passed',
                          'per_run_lifecycle': 'passed'}))

if __name__ == '__main__':
    main()
