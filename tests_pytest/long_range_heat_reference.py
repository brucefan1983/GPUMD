from itertools import product
from math import erfc

import numpy as np


_COULOMB = 14.399645


def _erfc(x):
    return np.fromiter((erfc(v) for v in x.flat), dtype=float, count=x.size).reshape(x.shape)


def _kernel(mode, k, alpha, volume):
    k2 = np.sum(k * k, axis=1)
    b2 = k2 / (4 * alpha**2)
    if mode != 'vdw':
        return (2 * np.pi * _COULOMB / volume) * np.exp(-b2) / k2
    b = np.sqrt(b2)
    return -(np.pi**1.5 * alpha**3 / (6 * volume)) * (
        (1 - 2 * b2) * np.exp(-b2) + 2 * np.sqrt(np.pi) * b**3 * _erfc(b)
    )


def reference(mode, positions, cell, source, gradient, cutoff, *, converged=False):
    assert mode in ('qnep1', 'qnep2', 'qnep3', 'vdw')
    cell = np.asarray(cell)
    if cell.ndim == 1:
        cell = np.diag(cell)
    volume = abs(np.linalg.det(cell))
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    alpha = np.pi / cutoff
    kmax = (12 if converged else 2 * np.pi) * alpha
    extent = np.ceil(kmax * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int)
    index = np.array(list(product(*(range(-n, n + 1) for n in extent))))
    k = index @ reciprocal
    norm = np.sum(k * k, axis=1)
    keep = (norm < kmax**2) & ((norm > 0) | (mode == 'vdw'))
    k = k[keep]

    phase = np.exp(1j * (positions @ k.T))
    waves = phase * np.sum(source[:, None] * phase.conj(), axis=0)
    field = np.sum(waves.real * _kernel(mode, k, alpha, volume), axis=1)
    if mode in ('qnep1', 'qnep3'):
        field -= _COULOMB * alpha / np.sqrt(np.pi) * source
    if mode == 'vdw':
        field += alpha**6 / 12 * source

    delta = positions[None, :, :] - positions[:, None, :]
    fractional = delta @ np.linalg.inv(cell)
    delta = (fractional - np.rint(fractional)) @ cell
    active = (np.linalg.norm(delta, axis=2) < cutoff) & ~np.eye(len(source), dtype=bool)

    def real_pairs(deformation):
        radius = np.linalg.norm(delta @ deformation, axis=2)
        pair = np.zeros_like(radius)
        pair[active] = 0.5 * _COULOMB * _erfc(alpha * radius[active]) / radius[active]
        return pair

    unit = np.eye(3)
    moment = np.zeros_like(positions, dtype=float)
    if mode == 'qnep1':
        real = real_pairs(unit) * source[None, :]
        field += np.sum(real, axis=1)
        moment += np.einsum('aj,ajm->am', real, delta)

    def strained_field(deformation):
        new_k = k @ np.linalg.inv(deformation).T
        new_volume = volume * np.linalg.det(deformation)
        result = np.sum(waves.real * _kernel(mode, new_k, alpha, new_volume), axis=1)
        if mode == 'qnep1':
            result += real_pairs(deformation) @ source
        return result

    h = 1.0e-5
    virial = np.empty((len(source), 3, 3))
    for mu in range(3):
        dk = h * unit[mu]
        derivative = (_kernel(mode, k + dk, alpha, volume)
                      - _kernel(mode, k - dk, alpha, volume)) / (2 * h)
        moment[:, mu] += np.sum(waves.imag * derivative, axis=1)
        for nu in range(3):
            strain = np.zeros((3, 3))
            strain[mu, nu] = h
            diff = strained_field(unit + strain) - strained_field(unit - strain)
            virial[:, mu, nu] = -source * diff / (2 * h)

    site_derivative = 2 * field
    if mode != 'vdw':
        site_derivative -= np.mean(site_derivative)
    virial += np.einsum('aim,a,ain->imn', -delta, site_derivative, gradient)
    correction = np.einsum('am,ain->imn', moment, gradient)
    return source * field, virial + correction, correction
