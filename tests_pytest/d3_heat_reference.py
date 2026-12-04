import numpy as np


D3_CUTOFF = 4.2
CN_CUTOFF = 1.95

BOHR = 0.5291772575069165
CN_RADIUS = 2 * 0.80628308 * BOHR
CN_REFERENCE = np.array([0.9118, 0.0])
C6_REFERENCE = np.array([[3.0267, 4.7379], [4.7379, 7.5916]]) * 0.597527426643772
C8_OVER_C6 = 3 * (2.00734898 * BOHR)**2


def geometry(box):
    lengths = np.array({'large': [14., 15., 16.], 'small': [1.87, 15., 16.]}[box])
    positions = np.array([[0, 0, 0], [.83, .12, .07], [.19, 1.08, -.13], [-.03, .21, 1.46]])
    return lengths, positions + 0.5 * lengths


def _site_energies(positions, damping):
    distance = np.linalg.norm(positions[:, None] - positions, axis=2)
    cn_pairs = (distance > 0) & (distance < CN_CUTOFF)
    contributions = np.zeros_like(distance)
    contributions[cn_pairs] = 1 / (1 + np.exp(-16 * (CN_RADIUS / distance[cn_pairs] - 1)))
    coordination = contributions.sum(axis=1)
    weights = np.exp(-4 * (coordination[:, None] - CN_REFERENCE)**2)
    weights /= weights.sum(axis=1, keepdims=True)
    c6 = weights @ C6_REFERENCE @ weights.T

    i, j = np.nonzero(np.triu((distance > 0) & (distance < D3_CUTOFF), k=1))
    r = distance[i, j]
    if damping == 'bj':
        radius = 0.4289 * np.sqrt(C8_OVER_C6) + 4.4407 * BOHR
        kernel = 1 / (r**6 + radius**6) + 0.7875 * C8_OVER_C6 / (r**8 + radius**8)
    elif damping == 'zero':
        r0 = 2.1823
        damp6 = 1 / (1 + 6 * (1.217 * r0 / r)**14)
        damp8 = 1 / (1 + 6 * (r0 / r)**16)
        kernel = damp6 / r**6 + 0.722 * C8_OVER_C6 * damp8 / r**8
    else:
        raise ValueError(f'Unsupported D3 damping: {damping}')
    half = -0.5 * c6[i, j] * kernel
    return (np.bincount(i, weights=half, minlength=len(positions))
            + np.bincount(j, weights=half, minlength=len(positions)))


def reference(damping, lengths, positions):
    span = np.ptp(positions, axis=0)
    if np.any(lengths[1:] - span[1:] <= D3_CUTOFF):
        raise ValueError('This H4 fixture requires isolated y and z directions.')
    copies = int(np.ceil((D3_CUTOFF + 2 * CN_CUTOFF + span[0]) / lengths[0]))
    shifts = np.arange(-copies, copies + 1)[:, None] * np.array([lengths[0], 0, 0])
    images = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    central = copies * len(positions) + np.arange(len(positions))
    energy = _site_energies(images, damping)[central]
    forces = np.empty((len(positions), 3))
    virial = np.empty((len(positions), 3, 3))
    h = 1e-5
    for i, site in enumerate(central):
        displacement = images - images[site]
        for beta in range(3):
            step = np.zeros_like(images)
            step[site, beta] = h
            derivative = (_site_energies(images + step, damping)
                          - _site_energies(images - step, damping)) / (2 * h)
            forces[i, beta] = -derivative.sum()
            virial[i, :, beta] = displacement.T @ derivative
    return energy, forces, virial
