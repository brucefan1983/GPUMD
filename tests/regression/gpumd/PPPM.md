# PPPM spacing regression tests

Both executables use the same PPPM input, mesh and comparison contracts.
Use identical compiler, architecture and feature flags; both executables must
use `-DDEBUG`.

The `pppm` focused suite is a subset of `full`.

## Shared checks

- Both executables must accept valid explicit spacing. Invalid spacing, command
  syntax and mesh-limit rejection are tested against the current executable in
  `tests/pytest/test_kspace_validation.py`, including the original exit status,
  diagnostic and generated-file checks.
- Every case compares the generated files and normalized stdout/stderr between
  baseline and candidate. No case disables cross-version comparison.
- The 24 original per-case mesh declarations are checked against the current
  executable in `tests/pytest/test_behavior_contracts.py`: initial mesh,
  even FFT-friendly sizes, target/actual spacing, frame count and final cell.
- Exactly one initial mesh message is required when forces are evaluated.
  No-force construction/destruction cases must not create a mesh.
- Mesh lines remain in the baseline/candidate stdout comparison.
- Both PPPM default-equivalence relations run in pytest. They compare omitted
  `kspace`, `kspace pppm`, `kspace pppm 1.0`, and late `kspace pppm 1.0`.
  Omitted and late explicit spacing remain differential cases; the other two
  are correctness-only variants.

## Numerical comparisons

The spacing, rounding, triclinic and grow/shrink comparisons use same-mesh
PPPM absolute bounds: `1e-7` for `thermo.out` and
`2e-5` for `state.xyz`, with zero relative tolerance. All numerical fields and
nonnumeric text are compared; nonfinite values are rejected. `neighbor.out`
remains byte-exact.

`qnep_pppm_future_bec` enables BEC and per-atom virial output in the second run,
checking initialization for consumers declared after the first run. The
absolute bounds for this case use zero relative tolerance.

| Output | Fields | Absolute bound |
|---|---|---|
| `bec.xyz` | Total `virial` tensor in each frame header | `1e-4` eV |
| `bec.xyz` | All other fields, including position, BEC, per-atom virial and header stress | `1e-5` |
| `thermo.out` | Pressure columns `sxx syy szz syz sxz sxy` | `1.2e-6` GPa |
| `thermo.out` | All other fields, including temperature, energies and cell vectors | `2e-7` |
| `dpdt.out` | All fields | `2e-6` |

With the same executable and a `28 x 28 x 28` mesh, two runs of the
1,080-atom fixture differed by `3.702054e-5` eV in the last total xx virial
and `4.2616e-7` GPa in the corresponding pressure. At the fixed volume of
`13918.1662` cubic angstroms, the virial bound gives a pressure contribution
of `160.2177 * 1e-4 / 13918.1662 = 1.1511e-6` GPa, rounded up to `1.2e-6` GPa.
Earlier calibration measured BEC drift up to `6.07e-6` and DPDT drift up to
`1e-6`. These bounds address repeatability with unordered single-precision
accumulations on this mesh. They do not measure solver accuracy or apply
to other cases.

When changing the build environment, validate these bounds with the same
executable on both sides on the target GPU. Inspect any numerical delta before
changing a bound.

## Box changes and validation scope

The grow/shrink cases expand the x thickness from 15.9 to 18.6 Angstrom,
then compress it to 15.9 Angstrom in a second run. The intended mesh sequence is
`16 x 16 x 16 -> 18 x 16 x 16 -> 20 x 16 x 16`; the x mesh stays at 20 during
compression. Both with- and without-per-atom-virial paths are exercised.
Same-mesh deformation, triclinic shear, short NPT, and two-run reuse cases are
retained. The final XYZ cell is checked independently, and the generated
outputs are compared between baseline and candidate.

Only the initial mesh is printed. These tests do not directly observe
intermediate mesh dimensions or FFT-plan rebuilds, and do not establish
PPPM/Ewald accuracy equivalence.

## Running the tests

1. Run manifest validation and `python3 -m pytest -q tests/regression/test_*.py`.
2. Run `tests/pytest/test_pppm_checks.py` for the oracle self-tests,
   `test_behavior_contracts.py` for mesh and default-equivalence oracles, and
   `test_kspace_validation.py` for invalid-input checks.
3. Check the setup by passing the same executable for both roles, as shown in
   [the regression overview](../README.md). Keep failing artifacts for numerical inspection.
4. Run `--suite full --keep-all` with the accepted and candidate GPUMD/NEP pairs.

The FFT radix policy builds on the idea in GPUMD PR #1800 / issue #1796.
