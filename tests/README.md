# GPUMD test suite

The tests are organized by user-visible functionality and by the purpose of the
check, not by the history of a particular feature's development.

| Directory | Purpose |
| --- | --- |
| [pytest/](pytest/README.md) | Single-version correctness: independent numerical references, physical relations, output and input validation, restart behavior. |
| [regression/gpumd/](regression/gpumd/README.md) | 142 differential simulation cases. |
| [regression/nep/](regression/nep/README.md) | 24 differential training and prediction cases. |
| [regression/nesk/](regression/nesk/README.md) | 36 independent differential training/prediction cases. |
| [regression/multigpu/](regression/multigpu/README.md) | Opt-in one-device NEP partition comparison and performance (not physical multi-GPU scaling). |
| `common/` | Shared read-only output validators and independent numerical oracles. |

Use a normal debug build on one GPU for ordinary acceptance. Optional NetCDF,
PLUMED, physical multi-GPU and sanitizer checks have separate requirements.
Do not add private-kernel accessors simply to support tests. Use representative
inputs and preserve every independently meaningful algorithm path. Do not
relax comparisons or update frozen reference values to make a failure pass.

## Coverage inventory

This inventory describes the test inputs and assertions, not a measured
source-code coverage percentage. New cases require successful local execution
and self-comparison before acceptance.

| Function | Primary checks |
| --- | --- |
| Classical potentials | Differential LJ, EAM Zhou, EAM Dai, EAM/alloy, ADP, MEAM (Ge 2NN), independent SW, Tersoff-1989, Tersoff-1988, Tersoff-mini. The new perturbed crystal cases compare potential energy, atomic forces, virials and heat currents. |
| NEP models | Differential NEP, NEP89, temperature-dependent NEP, qNEP, charge/vdW training; frozen numerical references, invariances and NVE conservation. TTT qNEP3, NEP-vdW and qNEP3-vdW with Ewald now exercise ordinary MD and heat-current consumers. |
| Long-range electrostatics | Ewald/PPPM, BEC, electric-field consumers, mesh and lifecycle checks; qNEP slab independent analytic correction and MD/training comparisons. |
| Spin NEP | Frozen independent model references, prediction, wall, spin/lattice integration and restart, minimization; opt-in diagnostics in [SPIN_VALIDATION.md](pytest/SPIN_VALIDATION.md). |
| Other potentials | Three ILP combinations and fixed-topology molecular dynamics in differential cases. |
| Ensembles and MC | Conventional ensembles, heat baths, PIMD/RPMD/TRPMD, special ensembles, thermodynamic integration, canonical/SGC/VCSGC/GCMC, Replica/REMD/PRD. |
| Static calculations | Tersoff phonon, NEP cohesive energy, SW elastic tensor (differential and independent cubic symmetry). |
| Thermal transport | HAC, HNEMD, SHC, HNEMDEC, viscosity, DOS/SDC/MSD, GKMA and HNEMA with a compact physical normal-mode fixture. |
| Ionic transport | `compute_ic` selected-type consumer in the qNEP3 TTT case; this is a differential check, not a converged conductivity calculation. |
| Structure and output | RDF, ADF, angular RDF, CNA, SRO, cluster, chunk, center of mass, orientational order, XRD, thermodynamics, XYZ, restart, observer, dipole/polarizability, active learning. |
| Enhanced sampling | Independent distance CV and harmonic-bias energy, force and virial, including periodic minimum image. |
| NEP training/prediction | 24 differential cases and representative loss, seed, model compatibility, training output and slab tests. |

### New representative differential cases

`t10_eam_dai_cu`, `t10_eam_alloy_cuni`, `t10_adp_ta`, `t10_meam_ge`, `t10_sw_si`, `t10_tersoff_mini_si`, `t10_tersoff_1988_c`, `t10_qnep3_ttt`, `t10_nep_vdw_ttt`, `t10_qnep3_vdw_ttt`, `t10_gkma`, `t10_hnema`, `t10_elastic_si`.

The T10 structures are deterministic test fixtures, not production-equilibrated
trajectories or fitted materials models. The cubic crystals use conventional
unit cells with fixed small coordinate perturbations, except the elastic Si
crystal which uses the analytic SW nearest-neighbor pair minimum and an ideal
diamond lattice. The Tersoff-1988 input adds its documented model header to the
existing tracked graphene Tersoff-1988 parameters. All other classical models
reference the tracked files in `potentials/` directly. The long-range synthetic
models reuse the public-format parameters of `pytest/test_qnep_slab.py`; the
neutral vdW model omits the charge head and dielectric scalar. Their 3D fixture
repeats the six-atom slab geometry in the two in-plane directions, now with TTT
boundaries. The LJ modal fixture uses the mass-weighted Hessian of an Ar
regular tetrahedron at the LJ pair minimum; eigenvectors are stored in the
native float32 component-major format documented for `eigenvector.in`.
The small perturbation of its equilibrium coordinates exercises nonzero forces.

### Deferred or incomplete coverage

* FCP requires a complete, licensed reference-position/force-constant dataset;
  ReaxFF requires a suitable `ffield.reax` and its wrapper. Neither complete
  dataset is tracked at the T9 base. Include them when validated inputs exist;
  `compute_react_count` should be assessed with a nontrivial ReaxFF example.
* External DP/NNAP/WPE builds, NetCDF, PLUMED and physical multi-GPU remain
  opt-in or environment-dependent; skipped tests do not establish coverage.
* LSQT is stochastic and preliminary; `compute_es`, `compute_extrapolation`
  positive path (ASI input), `dump_cg`, `dump_shock_nemd`, `electron_stop`,
  random force and indenter actions need dedicated valid examples/oracles.
  They are not claimed covered by T10. Revisit when their implementations are
  changed. Ordinary NEP phonon and analytic Hessian paths need a separate
  targeted case rather than extending the slow pytest smoke matrix.
* A full double-precision derivative-validation implementation is not part of
  this consolidation. The removed loose mixed-precision force-difference
  test is not reinstated. Existing slab-correction and PLUMED-specific checks
  are unaffected.

## Local acceptance

Run from the repository root; preserve the last accepted `src_old` executables.

```sh
python3 tests/regression/run_regression.py --repo-root "$PWD" --check-manifest
python3 -m pytest -q tests/regression/test_*.py \
    tests/pytest/test_post_checks.py tests/pytest/test_pppm_checks.py \
    tests/pytest/test_framework_helpers.py \
    tests/pytest/test_behavior_contracts.py::test_contract_inventory
CUDA_VISIBLE_DEVICES=0 python3 -m pytest -q tests/pytest/ --require-executables -rs \
    --durations=30 --junitxml=pytest-timing.xml
```

First validate new differential inputs against the same candidate executable:

```sh
python3 tests/regression/run_regression.py --repo-root "$PWD" \
    --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" \
    --suite full --program gpumd --case 't10_*' --device 0 --keep-all
```

Then use the full 166-case GPUMD/NEP differential acceptance command:

```sh
python3 tests/regression/run_regression.py --repo-root "$PWD" \
    --baseline "$PWD/src_old/gpumd" --candidate "$PWD/src/gpumd" \
    --baseline-nep "$PWD/src_old/nep" --candidate-nep "$PWD/src/nep" \
    --suite full --device 0
python3 tests/regression/nesk/run_regression.py --old ./src_old/nesk --new ./src/nesk
```

A full pass and successful relevant CI are required before updating `src_old`.
The accepted T9 pytest timing baseline was 631 passed, 209 skipped and 97
subtests passed in 593.95 s. Keep ordinary single-GPU correctness testing near
ten minutes; do not remove unique coverage just to meet a timing target.
