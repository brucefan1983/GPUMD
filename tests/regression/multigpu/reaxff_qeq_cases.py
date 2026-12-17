import array
import math
import random
import sys
from pathlib import Path

long_box = sys.argv[1:] == ['--long']
if sys.argv[1:] and not long_box:
    raise SystemExit('Expected zero arguments or --long')
water_dims = (6, 8, 36) if long_box else (12, 12, 12)
pe_dims = (8, 9, 24) if long_box else (12, 12, 12)
if not Path('ffield.reax.cho').is_file():
    raise SystemExit('Run in a temporary directory with ffield.reax.cho')
if any((Path(name + suffix).exists() for name in ('water', 'pe') for suffix in ('.bin', '.txt'))):
    raise SystemExit('Expected an empty case directory apart from ffield.reax.cho')
rng = random.Random(350779)


def write(name, symbols, box, atoms):
    n = len(atoms)
    assert n == 41472 and min(box) > 22
    mass = [15.999 if name == 'water' else 12.011, 1.008]
    Path(name + '.txt').write_text('reaxff 2 ' + symbols + '\nffield ffield.reax.cho\nprecision single\nqeq 1\n')
    typ = [a[0] for a in atoms]
    x = []
    v = []
    m = [mass[t] for t in typ]
    for k in range(3):
        x.extend((a[k + 1] % box[k] for a in atoms))
        w = [rng.gauss(0, math.sqrt(8.617343e-05 * 300 / mi)) for mi in m]
        mean = sum((mi * vi for mi, vi in zip(m, w))) / sum(m)
        v.extend((vi - mean for vi in w))
    fac = math.sqrt((3 * n - 3) * 8.617343e-05 * 300 / sum((m[i % n] * vi * vi for i, vi in enumerate(v))))
    with open(name + '.bin', 'wb') as f:
        array.array('i', [n] + typ).tofile(f)
        array.array('d', list(box) + x + [vi * fac for vi in v] + m).tofile(f)
    print('%-6s N=%d box %.4f x %.4f x %.4f A, initial T=300 K, dt=0.2 fs' % (name, n, *box))


def noise():
    return rng.uniform(-0.02, 0.02)


def direction(d, sub):
    return [(1 - 2 * sub) * e / math.sqrt(3) for e in d]


def unit(w):
    scale = 1 / math.sqrt(sum(q * q for q in w))
    return [q * scale for q in w]


a = 6.22
water = []
dirs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
for x in range(water_dims[0]):
    for y in range(water_dims[1]):
        for z in range(water_dims[2]):
            for i, j, k in [(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0)]:
                for sub in [0, 1]:
                    o = [a * (l + (b + sub) / 4) + noise() for l, b in zip((x, y, z), (i, j, k))]
                    water.append((0, *o))
                    u = direction(dirs[(i // 2) ^ sub], sub)
                    v = direction(dirs[3 - i // 2], sub)
                    bc = unit([m + n for m, n in zip(u, v)])
                    df = unit([m - n for m, n in zip(u, v)])
                    t = math.radians(104.5 / 2)
                    for sign in (-1, 1):
                        h = [
                            r + 0.965 * (b * math.cos(t) + sign * d * math.sin(t)) + 0.2 * noise()
                            for r, b, d in zip(o, bc, df)
                        ]
                        water.append((1, *h))
write('water', 'O H', [a * n for n in water_dims], water)

pe = []
dz = 1.276
dx = math.sqrt(1.53 ** 2 - dz ** 2) * 0.5
for i in range(pe_dims[0]):
    for j in range(pe_dims[1]):
        phi = rng.uniform(-0.17, 0.17)
        cs, sn = (math.cos(phi), math.sin(phi))
        shift = rng.random() * 2 * dz
        for k in range(8 * pe_dims[2]):
            sign = 1 if k % 2 == 0 else -1
            X, Y, Z = ((i + 0.5) * 5.2 + noise(), (j + 0.5) * 4.65 + noise(), k * dz + shift + noise())
            for typ, u, w in [(0, dx, 0.0), (1, dx + 0.629, 0.89), (1, dx + 0.629, -0.89)]:
                pe.append((typ, X + sign * u * cs - w * sn, Y + sign * u * sn + w * cs, Z))
write('pe', 'C H', [5.2 * pe_dims[0], 4.65 * pe_dims[1], 8 * pe_dims[2] * dz], pe)

if long_box:
    with Path('water_fixed.txt').open('x') as out:
        out.write(Path('water.txt').read_text().replace('qeq 1', 'qeq 0'))
    with Path('chain.txt').open('x') as out:
        out.write(Path(__file__).with_name('reaxff_chain.txt').read_text())
    for name in ('water', 'pe'):
        for qeq in (0, 1):
            text = Path(name + '.txt').read_text().replace('precision single', 'precision double')
            text = text.replace('qeq 1', 'qeq ' + str(qeq)) + 'qeq_tol 1e-10\n'
            with Path(name + '_double_' + str(qeq) + '.txt').open('x') as out:
                out.write(text)
