import itertools
import random
from functools import lru_cache


@lru_cache(maxsize=24)
def silicon(axis="x", nx=36, length=None, sparse=False, pbc="T T T", skew=0, seeded=False, crossing=False,
            charge=False, uniform=False, crossing_planes=(0.0, 0.5), width=3):
    axis_id = "xyz".index(axis)
    size = [width, width, width]
    size[axis_id] = nx
    box = [5.44 * n for n in size]
    if length is not None:
        box[axis_id] = length
    basis = [(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0),
             (1, 1, 1), (1, 3, 3), (3, 1, 3), (3, 3, 1)]
    rng = random.Random(389)
    rows = []
    for cell in itertools.product(*[range(n) for n in size]):
        if sparse and nx // 4 <= cell[axis_id] < 3 * nx // 4:
            continue
        for site in basis:
            frac = [(cell[d] + 0.25 * site[d]) / size[d] for d in range(3)]
            pos = [frac[d] * box[d] + 0.094 + rng.uniform(-0.02, 0.02) for d in range(3)]
            pos[0] += skew * frac[1]
            vel = [rng.uniform(-0.003, 0.003) for d in range(3)]
            if crossing and frac[axis_id] in crossing_planes:
                pos[axis_id] = (frac[axis_id] or 1.0) * box[axis_id] - 0.001
                vel[axis_id] = 0.011
            i = len(rows)
            columns = pos + [28.085 if uniform else 28.085 + i * 0.000001] + ([] if seeded else vel) + [i % 3]
            if charge:
                columns.append(1 if i % 2 else -1)
            rows.append("Si " + " ".join(map(str, columns)))
    rng.shuffle(rows)
    schema = "species:S:1:pos:R:3:mass:R:1" + ("" if seeded else ":vel:R:3") + ":group:I:1"
    if charge:
        schema += ":charge:R:1"
    matrix = f"{box[0]} 0 0 {skew} {box[1]} 0 0 0 {box[2]}"
    return f'{len(rows)}\npbc="{pbc}" Lattice="{matrix}" Properties={schema}\n' + "\n".join(rows) + "\n"


def interfaces(p, axis='x', empty=False, spin=False, spin_velocity=False, skew=False, gap=True, seeded=False):
    d = 'xyz'.index(axis)
    bins = 9 * p + 1
    length = 3.5 * bins + .25
    box = [18.4, 19.2, 20.3]
    box[d] = length
    tilt = 1.3 if skew else 0
    matrix = f'{box[0]} 0 0 {tilt} {box[1]} 0 0 0 {box[2]}'
    schema = 'species:S:1:pos:R:3:mass:R:1' + ('' if seeded else ':vel:R:3') + ':group:I:1'
    if spin:
        schema += ':spin:R:3'
        if spin_velocity:
            schema += ':spin_vel:R:3'
    rng = random.Random(4632)
    rows = []
    sites = ((-.0007, 6, 8), (2.6, 6.7, 10), (-2.4, 7.1, 10.1),
             (4.8, 7, 8.6), (7.4, 6, 10.2), (-4.2, 5.4, 7.3), (2.3, 9.2, 7.6))
    for k in range(1 if empty else p):
        edge = 12 if empty else (k * bins // p) * length / bins
        for j, (x, y, z) in enumerate(sites):
            if k and j == 6:
                continue
            pos = [(edge + x) % length, y + .13 * k, z + .14 * k]
            if not gap and k == 0 and j in (1, 2):
                pos[2] = .2 if j == 1 else 20
            pos[0], pos[d] = pos[d], pos[0]
            pos[0] += tilt * pos[1] / box[1]
            vel = [rng.uniform(-.002, .002) for _ in range(3)]
            if j == 0:
                vel[d] = .018
            group = (k + j) % 2
            fields = []
            if spin:
                symbol, mass = ('Ge', 72.63) if j == 5 else ('Fe', 55.845)
                fields = [rng.uniform(-.8, .8) for _ in range(3)]
                if spin_velocity:
                    fields.extend(rng.uniform(-.003, .003) for _ in range(3))
            else:
                symbol, mass = ('O', 15.999) if j % 2 else ('H', 1.008)
            values = [symbol, *pos, mass + len(rows) * 1e-6, *([] if seeded else vel), group, *fields]
            rows.append(' '.join(map(str, values)))
    rng.shuffle(rows)
    return f'{len(rows)}\npbc="T T T" Lattice="{matrix}" Properties={schema}\n' + '\n'.join(rows) + '\n'
