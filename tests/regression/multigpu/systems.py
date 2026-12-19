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
