#!/usr/bin/env python3
"""Compare a tiny triclinic-cell run with explicit periodic-image enumeration."""

from itertools import product
from pathlib import Path
import sys


def data_rows(path):
    return [
        line.split()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} input.xyz output_base")
    xyz, output_base = sys.argv[1:]
    lines = Path(xyz).read_text().splitlines()
    number_of_atoms = int(lines[0])
    comment = lines[1]
    lattice_text = comment.split('Lattice="', 1)[1].split('"', 1)[0]
    values = [float(value) for value in lattice_text.split()]
    if len(values) != 9:
        raise AssertionError(f"expected 9 lattice values, got {len(values)}")
    vectors = [values[i : i + 3] for i in range(0, 9, 3)]
    atoms = []
    for line in lines[2 : 2 + number_of_atoms]:
        fields = line.split()
        if len(fields) != 4 or fields[0] != "C":
            raise AssertionError(f"unexpected atom row: {line}")
        atoms.append(tuple(map(float, fields[1:])))
    if len(atoms) != number_of_atoms:
        raise AssertionError("atom count does not match the XYZ header")

    # Default carbon radius 1.70 A with cutoff 1.2 gives a 2.04 A bond limit.
    cutoff_sq = 2.04**2
    edges = []
    for i in range(number_of_atoms):
        for j in range(i + 1, number_of_atoms):
            displacement = [atoms[i][d] - atoms[j][d] for d in range(3)]
            distances_sq = []
            for image in product(range(-1, 2), repeat=3):
                vector = [
                    displacement[d] + sum(image[k] * vectors[k][d] for k in range(3))
                    for d in range(3)
                ]
                distances_sq.append(sum(component * component for component in vector))
            if min(distances_sq) <= cutoff_sq:
                edges.append((i, j))

    expected_edges = [(0, 1), (2, 3), (4, 5)]
    if edges != expected_edges:
        raise AssertionError(f"independent image enumeration found edges {edges}")

    parent = list(range(number_of_atoms))

    def find(atom):
        while parent[atom] != atom:
            parent[atom] = parent[parent[atom]]
            atom = parent[atom]
        return atom

    degree = [0] * number_of_atoms
    for i, j in edges:
        parent[find(j)] = find(i)
        degree[i] += 1
        degree[j] += 1
    components = {}
    for atom in range(number_of_atoms):
        root = find(atom)
        components[root] = components.get(root, 0) + 1
    species = {}
    for size in components.values():
        formula = "C" if size == 1 else f"C{size}"
        species[formula] = species.get(formula, 0) + 1

    actual_species = {(row[1], int(row[2])) for row in data_rows(output_base + ".species.out")}
    actual_bonds = {(row[1], int(row[2])) for row in data_rows(output_base + ".bond.out")}
    actual_coord = {(row[1], int(row[2]), int(row[3])) for row in data_rows(output_base + ".coord.out")}
    expected_coord = {
        ("C", coordination, degree.count(coordination)) for coordination in range(5)
    }
    if actual_species != set(species.items()):
        raise AssertionError(f"species differ: expected {species}, got {actual_species}")
    if actual_bonds != {("C-C", len(edges))}:
        raise AssertionError(f"bond counts differ: expected {len(edges)}, got {actual_bonds}")
    if actual_coord != expected_coord:
        raise AssertionError(f"coordination differs: expected {expected_coord}, got {actual_coord}")
    print("triclinic periodic-image geometry oracle: PASS (3 dimers, 3 bonds)")


if __name__ == "__main__":
    main()
