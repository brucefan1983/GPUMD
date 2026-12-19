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


"""Deterministic NEP89 inputs; all coordinates and velocities use XYZ units."""

import math
from pathlib import Path
import random

from checks import BIN_WIDTH, CheckError, frames, header

POTENTIAL = 'potentials/nep/nep89_20250409/nep89_20250409.txt'
WATER = 'tests/pytest/fixtures/structures/water-nat63-from-md.xyz'
PROPERTIES = 'precision double mass velocity force potential virial group_labels unwrapped_position'
NAMES = ('axis_x', 'axis_y', 'axis_z', 'auto', 'triclinic', 'alloy',
         'nonuniform', 'empty', 'partial_pbc', 'migration', 'nvt', 'npt',
         'multi_run', 'append', 'restart', 'water', 'energy_solid', 'energy_water')
DT = 0.5
PARTITIONS = 3
DAILY = (
    ('axis_x', 1, 100), ('water', 2, 100), ('tilted_alloy', 3, 100),
    ('nvt', 4, 100), ('npt', 8, 100), ('partial_pbc', 2, 20),
    ('activation', 3, 10), ('slab_z', 4, 10), ('slab_x', 8, 10),
    ('grow_centers', 2, 10), ('grow_local', 2, 10),
    ('cross_zbl', 2, 10), ('nep_temperature', 2, 10),
    ('multi_run', 3, 20), ('restart', 3, 20), ('models', 2, 3),
)
STAGE = (
    ('energy_solid', 4, 1000), ('energy_water', 8, 1000),
    ('water_migration', 3, 10000), ('fixed_water', 8, 1),
)
PERFORMANCE = {'solid': (4, 5, 6), 'water': (27, 18, 36)}
WARMUP = 10
STEPS = 100
REPEATS = 3


def prepare_atoms(atoms, rng):
    rng.shuffle(atoms)  # Input IDs deliberately differ from spatial order.
    for i, atom in enumerate(atoms):
        atom[3] += i * 1e-8  # Unique mass tags independently check atom order.
    total_mass = math.fsum(atom[3] for atom in atoms)
    mean = [math.fsum(atom[3] * atom[2][j] for atom in atoms) / total_mass for j in range(3)]
    for atom in atoms:
        for j in range(3):
            atom[2][j] -= mean[j]


def crystal(variant='solid', axis=0, partitions=PARTITIONS, width=8):
    a = 3.615
    dims = [width] * 3
    dims[axis] = 12 * partitions
    box = [[a * dims[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
    if variant in ('triclinic', 'tilted_alloy'):
        box[1][0], box[2][1] = 1.2, 0.8
    rng = random.Random(1906)
    atoms = []
    basis = ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                for b in basis:
                    frac = [(i + s + .015 + rng.uniform(-.002, .002)) / d
                            for i, s, d in zip((ix, iy, iz), b, dims)]
                    if variant == 'empty' and not (.18 / partitions < frac[0] < .78 / partitions):
                        continue
                    if variant == 'nonuniform' and frac[0] > .4 and rng.random() < .6:
                        continue
                    pos = [sum(frac[k] * box[k][j] for k in range(3)) for j in range(3)]
                    element = rng.choice(('Cu', 'Ni', 'Al')) if variant in ('alloy', 'tilted_alloy') else 'Cu'
                    mass = {'Cu': 63.546, 'Ni': 58.6934, 'Al': 26.9815385}[element]
                    sigma = math.sqrt(8.617343e-5 * 300 / mass) / 10.18051
                    atoms.append([element, pos, [rng.gauss(0, sigma) for _ in range(3)], mass])
    prepare_atoms(atoms, rng)
    if variant == 'migration':
        for atom in atoms:
            atom[2][axis] -= .2 / DT
    return {'box': box, 'pbc': (True, False, True) if variant == 'partial_pbc'
            else (True, True, True), 'atoms': atoms}


def water(repo, repeats=None, partitions=PARTITIONS):
    # Reuse an MD snapshot of 21 water molecules; no melting/equilibration run.
    if repeats is None:
        repeats = (4 * partitions, 2, 4)
    frame = only_frame(Path(repo) / WATER)
    species = frame['data'].get('species', [])
    if (frame['n'] != 63 or species.count('H') != 42 or species.count('O') != 21 or
            frame['schema'] != {'species': ('S', 1), 'pos': ('R', 3)} or
            frame['meta'].get('pbc', '').upper().split() != ['T', 'T', 'T']):
        raise CheckError('Expected the periodic 63-atom liquid-water snapshot: ' + WATER)
    lattice = header(frame, 'lattice', 9)
    box = [lattice[i:i + 3] for i in (0, 3, 6)]
    rng = random.Random(1906)
    atoms = []
    for ix in range(repeats[0]):
        for iy in range(repeats[1]):
            for iz in range(repeats[2]):
                shift = [sum(n * row[j] for n, row in zip((ix, iy, iz), box)) for j in range(3)]
                for i, element in enumerate(species):
                    pos = [frame['data']['pos'][3 * i + j] + shift[j] for j in range(3)]
                    mass = {'H': 1.008, 'O': 15.999}[element]
                    sigma = math.sqrt(8.617343e-5 * 300 / mass) / 10.18051
                    atoms.append([element, pos, [rng.gauss(0, sigma) for _ in range(3)], mass])
    prepare_atoms(atoms, rng)
    return {'box': [[value * copies for value in row] for copies, row in zip(repeats, box)],
            'pbc': (True, True, True), 'atoms': atoms}


def write_state(path, state):
    with Path(path).open('w', encoding='utf-8') as out:
        out.write('{}\nLattice="{}" pbc="{}" '.format(
            len(state['atoms']), ' '.join(format(x, '.17g') for row in state['box'] for x in row),
            ' '.join('T' if p else 'F' for p in state['pbc'])))
        out.write('Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1:group:I:1\n')
        for i, (element, pos, vel, mass) in enumerate(state['atoms']):
            out.write(element + ' ' + ' '.join(format(x, '.17g') for x in pos + vel + [mass]) +
                      ' {}\n'.format(i % 3))


def only_frame(path):
    iterator = frames(path)
    first = next(iterator, None)
    if first is None or next(iterator, None) is not None:
        raise CheckError('{}: expected exactly one XYZ frame'.format(path))
    return first


def snapshot_to_input(source, destination):
    # Retain species, mass, velocities and group/ID order from a real restart.
    frame = only_frame(source)
    required = {'species': ('S', 1), 'pos': ('R', 3), 'vel': ('R', 3),
                'mass': ('R', 1), 'group': ('I', 1)}
    if frame['schema'] != required:
        raise CheckError('{}: unexpected restart schema'.format(source))
    Path(destination).write_bytes(Path(source).read_bytes())


def segment(steps=10, interval=5, ensemble='nve', selected=True, restart=True, thermo=None):
    text = 'ensemble {}\ndump_thermo {}\n'.format(ensemble, thermo or interval)
    text += 'dump_xyz {} state.xyz {}\n'.format(interval, PROPERTIES)
    if selected:
        text += 'dump_xyz {} selected.xyz group 0 1 {}\n'.format(interval, PROPERTIES)
    if restart:
        text += 'dump_restart {}\n'.format(steps)
    return text + 'run {}\n'.format(steps)


def activation(partitions):
    state = crystal('empty', partitions=partitions, width=5)
    cut = BIN_WIDTH * (int(state['box'][0][0] / BIN_WIDTH) // partitions)
    delta = cut - .5 - max(atom[1][0] for atom in state['atoms'])
    for atom in state['atoms']:
        atom[1][0] += delta
        atom[2][0] += .4 / DT
    return state


def slab(axis, partitions):
    bins, cut, sign = (35, 26, 1) if axis == 2 else (69, 43, -1)
    if cut not in [i * bins // partitions for i in range(1, partitions)]:
        raise CheckError('Cut is not a slab boundary')
    box = [[24, 0, 0], [0, 24, 0], [0, 0, 24]]
    box[axis][axis] = BIN_WIDTH * bins + 1.e-6
    atoms = []
    for i in range(bins):
        edge = i + int(sign > 0)
        pos = [7.1, 7.1, 7.1]
        pos[axis] = BIN_WIDTH * edge - sign * .015
        vel = [0., 0., 0.]
        if edge in (0, cut, bins):
            vel[axis] = sign * .002 / DT
        atoms.append(('Cu', pos, vel, 63 + i / 128))
    return {'box': box, 'pbc': (True,) * 3, 'atoms': atoms}


def correctness(name, partitions=PARTITIONS, steps=None):
    if steps is None:
        steps = 100 if name.startswith('energy_') else 10
        if name == 'multi_run':
            steps = 15
    axis = 'xyz'.index(name[-1]) if name.startswith(('axis_', 'slab_')) else 0
    if name == 'tilted_alloy' or (name == 'partial_pbc' and partitions == 1):
        axis = 1
    if name == 'nvt':
        axis = 2
    direction = '' if name in ('auto', 'npt') else ' ' + 'xyz'[axis]
    dt = 0 if name == 'fixed_water' else DT
    text = 'potential potential.txt{}\ntime_step {}\n'.format(direction, dt)
    spec = {'name': name, 'axis': axis, 'partitions': partitions, 'executions': 1,
            'steps': [steps], 'selected': True, 'kind': 'short', 'changing_box': False}
    if name.startswith('energy_'):
        text += 'ensemble nve\ndump_thermo 10\nrun {}\n'.format(steps)
        spec.update(kind='energy', times=[], selected=False, samples=steps // 10)
    elif name == 'multi_run':
        middle = steps - 10
        text += segment(5, 5)
        if steps == 20:
            text += 'change_box 3.5 3.5 0\n' + segment(middle, middle) + 'change_box -3.5 -3.5 0\n'
            spec.update(times=[5 * dt, (steps - 5) * dt, steps * dt], resize=True)
        else:
            text += 'ensemble nve\nrun {}\nchange_box .01 .02 .03\n'.format(middle)
            spec.update(times=[5 * dt, steps * dt])
        text += segment(5, 5)
        spec.update(steps=[5, middle, 5], changing_box=True)
    else:
        ensemble = 'nve'
        if name in ('nvt', 'nep_temperature'):
            ensemble = 'nvt_ber 300 300 100'
        if name == 'npt':
            ensemble = 'npt_ber 300 300 100 0 100 1000'
        interval = max(1, steps // 2)
        if name == 'water' and steps == 100:
            interval = 10
            spec.update(selected=False, recheck=True)
        if name == 'water_migration':
            interval = steps // 10
            spec.update(selected=False, kind='migration', samples=steps // 10)
        if name == 'fixed_water':
            spec.update(selected=False)
        text += segment(steps, interval, ensemble, spec['selected'],
                        thermo=10 if spec['kind'] == 'migration' else interval)
        spec['times'] = [i * dt for i in range(interval, steps + 1, interval)]
        spec['changing_box'] = name == 'npt'
        if name in ('nvt', 'npt', 'nep_temperature'):
            spec['berendsen'] = {'temperature': 300, 'tau': 100}
        if name == 'append':
            spec['executions'] = 2
            spec['times'] *= 2
    return text, spec


def performance(phase, partitions=PARTITIONS):
    tile = PERFORMANCE[phase]
    if phase == 'water' and partitions == 8:
        tile = tile[::-1]
    text = 'replicate {} {} {}\npotential potential.txt x\n'.format(*tile)
    text += 'time_step {}\nensemble nve\nrun {}\n'.format(DT, WARMUP)
    # One final thermo sample synchronizes GPU work before GPUMD stops its timer.
    text += 'ensemble nve\ndump_thermo {}\nrun {}\n'.format(STEPS, STEPS)
    return text
