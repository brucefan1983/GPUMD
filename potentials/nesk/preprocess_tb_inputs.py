#!/usr/bin/env python3
"""
Convert DeePTB trajectory/band data to GPUMD TB multi-frame XYZ input.

Inputs (default names inside --data):
    xdat.traj       ASE trajectory; Cartesian positions and cell in Angstrom
    kpoints.npy    fractional reciprocal coordinates, without a 2*pi factor
    eigs.npy       reference band energies in eV

Supported array shapes:
    kpoints: (n_kpoint, 3), shared by all structures, or
             (n_structure, n_kpoint, 3), one array per structure
    eigs:    (n_structure, n_kpoint, n_band), or
             (n_kpoint, n_band) for a single structure

Output:
    --out/train.xyz (or --out/test.xyz with --filename test.xyz)

Each XYZ frame contains Lattice, Properties, pbc, nkpoints, kpoints, nbands
and bands in its header, followed by species and Cartesian positions.
All structures, atom order, k-point order, reference bands and the energy
zero are preserved. No wrapping, sorting, energy shift or train/test split
is applied. Every structure must have a finite, nonsingular 3D-periodic cell.

GPUMD master checked: 29fdd27b9d1ed962daeaa786b14dd1f8a5c39b1c
    src/main_tb/dataset.cu
Select the reference-band window later with band_range in tb.in.

Requirements: Python >= 3.8, numpy, ase

Examples:
    python preprocess_tb_inputs.py --data ./DeePTB_data --out ./tb_case
    python preprocess_tb_inputs.py --data ./DeePTB_test --out ./tb_case \
        --filename test.xyz
    python preprocess_tb_inputs.py --data ./data --out ./tb_case \
        --traj 'xdat(1).traj' --kpoints 'kpoints(1).npy' --eigs 'eigs(1).npy'
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from ase.io import read


def load_array(path: Path) -> np.ndarray:
    """Read real numeric arrays without enabling Python pickle loading."""
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        array.close()
        raise ValueError(f"{path}: expected a single .npy array.")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected real numeric data, got {array.dtype}.")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path}: contains NaN, Inf or values outside float64 range.")
    return array


def validate_inputs(structures, kpoints: np.ndarray, eigs: np.ndarray) -> np.ndarray:
    """Validate the input and normalize single-structure band arrays."""
    if not structures:
        raise ValueError("The trajectory contains no structures.")
    if eigs.ndim == 2:
        eigs = eigs[np.newaxis, :, :]
    if eigs.ndim != 3 or any(size == 0 for size in eigs.shape):
        raise ValueError(
            f"Unexpected eigs shape {eigs.shape}; expected nonempty "
            "(n_structure, n_kpoint, n_band), or (n_kpoint, n_band) "
            "for a single structure. Spin-resolved arrays must be prepared "
            "as a separate supported dataset before conversion."
        )

    ns, nk, _ = eigs.shape
    if len(structures) != ns:
        raise ValueError(
            f"Structure count mismatch: trajectory has {len(structures)}, "
            f"eigs has {ns}."
        )
    if kpoints.shape not in ((nk, 3), (ns, nk, 3)):
        raise ValueError(
            f"Unexpected kpoints shape {kpoints.shape}; expected "
            f"({nk}, 3) or ({ns}, {nk}, 3), matching eigs."
        )

    for index, atoms in enumerate(structures):
        label = f"Trajectory frame {index} (zero-based)"
        if len(atoms) == 0:
            raise ValueError(f"{label}: no atoms.")
        if not np.all(atoms.pbc):
            raise ValueError(
                f"{label}: pbc={atoms.pbc.tolist()}; GPUMD TB requires "
                "periodicity in all three lattice directions."
            )
        if not np.all(np.isfinite(atoms.positions)):
            raise ValueError(f"{label}: coordinates contain NaN or Inf.")
        cell = np.asarray(atoms.cell, dtype=np.float64)
        if not np.all(np.isfinite(cell)):
            raise ValueError(f"{label}: lattice contains NaN or Inf.")
        volume = float(abs(np.linalg.det(cell)))
        if not np.isfinite(volume) or volume < 1.0e-12:
            raise ValueError(f"{label}: singular or invalid lattice.")
    return eigs


def numbers(array) -> str:
    """17 significant digits preserve finite float64 values on round-trip."""
    return " ".join(format(float(value), ".17g") for value in np.ravel(array, order="C"))


def write_xyz(structures, kpoints: np.ndarray, eigs: np.ndarray, output: Path) -> None:
    """Write all frames, replacing the output only after a successful write."""
    output.parent.mkdir(parents=True, exist_ok=True)
    shared_kpoints = numbers(kpoints) if kpoints.ndim == 2 else None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for index, atoms in enumerate(structures):
                frame_kpoints = (
                    shared_kpoints if shared_kpoints is not None else numbers(kpoints[index])
                )
                nk, nb = eigs[index].shape
                stream.write(f"{len(atoms)}\n")
                stream.write(
                    f'Lattice="{numbers(atoms.cell.array)}" '
                    'Properties=species:S:1:pos:R:3 pbc="T T T" '
                    f'nkpoints={nk} kpoints="{frame_kpoints}" '
                    f'nbands={nb} bands="{numbers(eigs[index])}"\n'
                )
                for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
                    stream.write(f"{symbol} {numbers(position)}\n")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert DeePTB xdat.traj/kpoints.npy/eigs.npy to GPUMD TB XYZ."
    )
    parser.add_argument("--data", required=True, type=Path, help="Input directory")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument(
        "--filename", default="train.xyz", choices=("train.xyz", "test.xyz"),
        help="Output filename (default: train.xyz)"
    )
    parser.add_argument(
        "--traj", default=Path("xdat.traj"), type=Path,
        help="Trajectory path, absolute or relative to --data (default: xdat.traj)"
    )
    parser.add_argument(
        "--kpoints", default=Path("kpoints.npy"), type=Path,
        help="K-point array path, absolute or relative to --data (default: kpoints.npy)"
    )
    parser.add_argument(
        "--eigs", default=Path("eigs.npy"), type=Path,
        help="Band array path, absolute or relative to --data (default: eigs.npy)"
    )
    args = parser.parse_args()

    try:
        paths = [args.data / name for name in (args.traj, args.kpoints, args.eigs)]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Input file does not exist: {path}")
        structures = read(paths[0], index=":")
        kpoints = load_array(paths[1])
        eigs = validate_inputs(structures, kpoints, load_array(paths[2]))
        output = args.out / args.filename
        write_xyz(structures, kpoints, eigs, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    ns, nk, nb = eigs.shape
    natoms = [len(atoms) for atoms in structures]
    elements = list(dict.fromkeys(
        symbol for atoms in structures for symbol in atoms.get_chemical_symbols()
    ))
    print("Conversion completed.")
    print(f"  structures       : {ns}")
    print(f"  atoms/structure  : min={min(natoms)}, max={max(natoms)}")
    print(f"  k-points/frame   : {nk}")
    print(f"  reference bands  : {nb} (all retained)")
    print(f"  output           : {output}")
    print(f"  type keyword     : type {len(elements)} {' '.join(elements)}")
    print()
    print(f"Select band_range in tb.in: 0 <= band_min < band_max <= {nb}.")
    print("The selected band count must also fit the chosen orbital basis.")


if __name__ == "__main__":
    main()
