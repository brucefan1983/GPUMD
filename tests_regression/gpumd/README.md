# GPUMD simulation regression tests

This directory contains the 234 `gpumd` cases, their fixtures, and all 25
cross-case relations. MD simulations using NEP potentials belong here;
training and prediction with the `nep` executable belong in `../nep/`.

Run from the repository root using the shared entry point:

```bash
python3 tests_regression/run_regression.py \
  --repo-root "$PWD" \
  --baseline "$PWD/src_old/gpumd" \
  --candidate "$PWD/src/gpumd" \
  --suite full --program gpumd --device 0
```

This selects the simulation part of the full suite. Acceptance of the complete
regression package also requires the NEP cases; use the combined command in
the [main README](../README.md) to run all 258 cases and 25 relations.

Paths beginning with `package:` in this directory's `manifest.json` are
relative to `tests_regression/`. Public potentials and examples use `repo:`.
See [CONTRACT_SUITES.md](CONTRACT_SUITES.md) and [PPPM.md](PPPM.md) for checks
involving several cases and PPPM-specific checks.

## Fixed-topology molecular dynamics

The `molecular` suite runs four NVE steps for each of three systems. The
four-site carbon chain starts with a 90-degree proper torsion, direct Ewald
electrostatics and half-weight 1–4 LJ and Coulomb interactions. All six pairs
have explicit weights. The two SPC/Fw waters exercise PPPM and intramolecular
exclusions. Their five-point charge-assignment stencils are disjoint on the
80³ mesh to keep the floating-point charge sum reproducible. The isolated
improper starts at +45° with a −20° target and one neighbor across the boundary.

Build GPUMD with `-DDEBUG` so that `velocity 75` uses the same random sequence
on each launch. Each case checks the compile banner, then the runner compares
`thermo.out`, per-atom `state.xyz` and the potential and kinetic heat currents
in `compute.out` byte for byte. To repeat the current executable in two fresh
directories on device 0, run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python3 tests_regression/run_regression.py \
  --repo-root . --suite molecular \
  --baseline ./src/gpumd --candidate ./src/gpumd
```

For comparisons after a source change, use an accepted `-DDEBUG` build that
supports these molecular force-field terms as `--baseline`.
