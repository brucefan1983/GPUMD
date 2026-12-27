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

"""Generate fixed real-CG/solid-harmonic tables; requires NumPy, Torch, e3nn."""
from pathlib import Path
import subprocess

import numpy as np
import torch
from e3nn import o3

ROOT = Path(__file__).resolve().parents[2]


def derivative_table(polynomials):
    """Expand each Cartesian derivative on the solid harmonics of the preceding rank."""
    rows = []
    for rank in range(1, len(polynomials)):
        powers, lower = polynomials[rank - 1]
        higher_powers, higher = polynomials[rank]
        for axis in range(3):
            target = np.zeros((len(powers), higher.shape[1]))
            for power, coeff in zip(higher_powers, higher):
                if power[axis]:
                    reduced = list(power)
                    reduced[axis] -= 1
                    target[powers.index(tuple(reduced))] += power[axis] * coeff
            expansion = np.linalg.lstsq(lower, target, rcond=None)[0]
            expansion[np.abs(expansion) < 1e-12] = 0
            assert np.max(np.abs(lower @ expansion - target)) < 1e-12
            for m, n in zip(*np.nonzero(expansion.T)):
                rows.append((rank*rank + m, axis, (rank-1)**2 + n, expansion[n,m]))
    return sorted(rows)


def main():
    license = (ROOT/'src/utilities/nep_utilities.cuh').read_text().split('*/', 1)[0] + '*/'
    output = [license,
        '#pragma once',
        'namespace nep_spin {',
        'struct Coupling { int l1, l2, lout, a, b, m; double value; };',
        'static const Coupling couplings[] = {',
    ]
    for l1 in range(5):
        for l2 in range(5):
            for lo in range(abs(l1-l2), min(l1+l2, 4)+1):
                cg = o3.wigner_3j(l1, l2, lo, dtype=torch.float64).numpy()*np.sqrt(2*lo+1)
                for a, b, m in zip(*np.where(np.abs(cg) > 1e-14)):
                    output.append(f'  {{{l1}, {l2}, {lo}, {a}, {b}, {m}, {cg[a,b,m]:.17g}}},')
    output += [
        '};',
        'struct Harmonic { int component, x, y, z; double value; };',
        'static constexpr Harmonic harmonics[] = {',
    ]
    # Recover the sparse homogeneous polynomials, not an approximation on a sphere.
    # An overdetermined full-rank monomial system is sufficient for ranks <= 4.
    xyz = np.random.default_rng(9732).normal(size=(140, 3))
    polynomials = []
    for rank in range(5):
        powers = [(a,b,rank-a-b) for a in range(rank+1) for b in range(rank-a+1)]
        matrix = np.array([np.prod(xyz**p, axis=1) for p in powers]).T
        values = o3.spherical_harmonics(
            rank, torch.tensor(xyz), False, normalization='component').numpy()
        coefficients = np.linalg.lstsq(matrix, values, rcond=None)[0]
        assert np.max(np.abs(matrix@coefficients-values)) < 2e-11
        coefficients[np.abs(coefficients) <= 1e-12] = 0
        polynomials.append((powers, coefficients))
        for k, power in enumerate(powers):
            for m in range(2*rank+1):
                if abs(coefficients[k,m]) > 1e-12:
                    output.append(f'  {{{rank*rank+m}, {power[0]}, {power[1]}, {power[2]}, '
                                  f'{coefficients[k,m]:.17g}}},')
    output += ['};', 'struct HarmonicDerivative { int output, axis, input; double coefficient; };',
               'static constexpr HarmonicDerivative harmonic_derivatives[] = {']
    for g, axis, lower, weight in derivative_table(polynomials):
        output.append(f'  {{{g}, {axis}, {lower}, {weight:.17g}}},')
    output += ['};', '}', '']
    destination = ROOT/'src/utilities/nep_spin/spin_tables.cuh'
    formatted = subprocess.check_output(
        ['clang-format', '--style=file', '--assume-filename='+str(destination)],
        input='\n'.join(output), text=True)
    destination.write_text(formatted)


if __name__ == '__main__':
    main()
