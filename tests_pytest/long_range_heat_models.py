import numpy as np


CUTOFF = 6.0
SYMBOLS = ("C", "N", "O", "Si")
FREE_SQRT_C6 = np.array([5.27681515, 3.80265220, 3.05310135, 13.49984686])
PARTNER = (1, 0, 3, 2)
CHARGE_SIGN = np.array([1.0, -1.0, -1.0, 1.0])
ANGULAR_WEIGHT = np.array([0.85, 1.2, 0.75, 1.1])
FAMILIES = ("qnep1", "qnep2", "qnep3", "nep_vdw", "qnep3_vdw")


def geometry(box_kind):
    lengths = np.array({"large": [16, 17, 18], "small": [11, 12.5, 13]}[box_kind], dtype=float)
    u = np.array([-1.10, 0.70, 0.58])
    v = np.array([0.72, 0.96, -0.48])
    positions = 0.5 * lengths + np.array([u, v, -u, -v])
    return SYMBOLS, lengths, positions


def model_text(family):
    if family not in FAMILIES:
        raise ValueError(f"Unknown model: {family}")
    parameters = []
    for sign in CHARGE_SIGN:
        parameters.extend([0.8, 1.35, 0, 0, 0])
        parameters.extend([0.3, 0, 0.9, 0, 0])
        parameters.extend([0.35, 0.42])
        parameters.extend([0, 0])
        if family.startswith("qnep"):
            parameters.extend([1.4 * sign, 0])
        if family.endswith("_vdw"):
            parameters.extend([0, 6.0])
    if family.startswith("qnep"):
        parameters.append(1)
    parameters.append(0)
    for partner in PARTNER:
        parameters.extend(float(neighbor == partner) for neighbor in range(len(SYMBOLS)))
    for partner in PARTNER:
        for neighbor, weight in enumerate(ANGULAR_WEIGHT):
            parameters.extend([float(neighbor == partner), weight])
    header = [
        f"nep {len(SYMBOLS)} {' '.join(SYMBOLS)}", "format_version 1", f"model {family}",
        f"cutoff {CUTOFF:g} {CUTOFF:g} 64 64", "n_max 0 1", "basis_size 0 0", "l_max 2 0 0",
        "ann 2 0", "energy_reference 0 0 0 0", f"@ parameters {len(parameters)}",
    ]
    return "\n".join(header + [str(value) for value in parameters] + ["@ q_scaler 5"] + ["1"] * 5) + "\n"


def amplitudes(family, symbols, lengths, positions):
    types = np.array([SYMBOLS.index(symbol) for symbol in symbols])
    bonds = positions[None, :, :] - positions[:, None, :]
    bonds -= lengths * np.rint(bonds / lengths)
    distance = np.linalg.norm(bonds, axis=2)
    active = (distance > 0) & (distance < CUTOFF)
    fc = np.where(active, 0.5 * (1 + np.cos(np.pi * distance / CUTOFF)), 0.0)
    unit = bonds / np.where(active, distance, 1.0)[:, :, None]
    partner_mask = np.array(PARTNER)[types, None] == types[None, :]
    radial = np.sum(fc * partner_mask, axis=1)
    angular_vectors = np.sum((fc * ANGULAR_WEIGHT[types])[:, :, None] * unit, axis=1)
    angular = 3.0 / (4.0 * np.pi) * np.sum(angular_vectors**2, axis=1)
    partner_angular = 3.0 / (4.0 * np.pi) * radial**2
    charge = None
    dispersion = None
    if family.startswith("qnep"):
        charge = 1.4 * CHARGE_SIGN[types] * np.tanh(0.8 * radial + 1.35 * partner_angular - 0.35)
    if family.endswith("_vdw"):
        hidden = np.tanh(0.3 * radial + 0.9 * angular - 0.42)
        dispersion = FREE_SQRT_C6[types] * np.exp(0.6 * hidden)
    return charge, dispersion


def gradients(family, symbols, lengths, positions):
    values = amplitudes(family, symbols, lengths, positions)
    n = len(positions)
    result = tuple(None if value is None else np.empty((n, n, 3)) for value in values)
    h = 1e-5
    for atom in range(n):
        for axis in range(3):
            offset = np.zeros_like(positions)
            offset[atom, axis] = h
            plus = amplitudes(family, symbols, lengths, positions + offset)
            minus = amplitudes(family, symbols, lengths, positions - offset)
            for out, hi, lo in zip(result, plus, minus):
                if out is not None:
                    out[:, atom, axis] = (hi - lo) / (2 * h)
    return result
