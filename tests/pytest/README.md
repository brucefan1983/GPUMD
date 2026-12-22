# GPUMD pytest suite

Automated tests for `gpumd` and `nep`, including numerical consistency, parser,
output, training, spin and replica checks. These complement the executable
comparisons in [tests/regression](../regression/README.md).

## Single-version behavior contracts

`test_behavior_contracts.py` preserves the 25 cross-case relations, nine
Active/MSD/energy-difference checks and 24 PPPM mesh checks previously executed
on both sides of the differential suite. It uses the current `gpumd` and `nep`
fixtures and runs each of the 55 original inputs once per executable in an
isolated temporary directory. Original relation IDs and numerical tolerances
are preserved. The two PPPM relations use the same strict numeric-text
comparator as regression; all other relations are byte-exact.

The case table is independent of the regression manifests. Read-only fixture
files and inputs needed by both suites have a single physical copy, at their
existing paths; correctness-only inputs are in `fixtures/contracts/`.
The shared strict output validators and independent numerical oracles live in
`tests/common/`. Their self-tests are `test_post_checks.py`, `test_pppm_checks.py`
and `test_framework_helpers.py`. When deleting or moving fixture files, check
both the manifests and `contract_cases.py` and the rejection tests.

Build both executables with `-DDEBUG` as for the original regression cases:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m pytest -q tests/pytest/test_behavior_contracts.py
```

The file contains 58 behavioral/numerical checks and one host-side inventory
check. Test stdout/stderr and generated outputs remain in pytest temporary
work directories for diagnosis. Run this file in addition to the complete
differential suite; it does not replace the comparison of retained numerical
paths.

## IO coverage and parser tests

`io_model_cases.py` defines valid model/structure pairs and explicit smaller
matrices for model-independent IO and grammar checks. Representative option variants are
retained; independent numerical checks cover distinct calculation paths. The representative IO matrix includes single- and multi-species
structures, triclinic and orthogonal cells, a liquid, and both qNEP modes.
The parser matrix includes an ordinary NEP and a qNEP; type-index boundary
checks use representative single- and multi-species structures. Invalid model
combinations are not collected in the three IO modules. Charge-dependent
numeric checks retain all available charge pairs, and physical checks retain
full matrices where the model or geometry changes the numerical path.
The ordinary NVE path is covered by the differential and conservation suites.
The separate CNA, SRO, cluster, chunk, observer and behavior-contract tests
retain independent checks using representative cases.
The deferred NEP phonon smoke placeholder is not collected; this is not new
NEP phonon coverage.

`test_parsing.py` retains model-file compatibility checks for the tracked
models and tests of the repository's own fixed-width output readers. Random
malformed-model fuzzing of calorine's internal `read_model` parser belongs in
calorine's own test suite.

## Prerequisites

- A GPU-equipped machine for executable-level tests. Parser and host-side checks
  can run without a GPU.
- Full correctness-suite dependencies include `ase`, `calorine`, `numpy`,
  `pytest`, `hypothesis`, and `scipy`. Install with:

  ```bash
  pip install ase calorine numpy pytest pytest-subtests hypothesis scipy
  ```

ASE and calorine are used for structure preparation, calculator integration,
and supported output readers. Native rejection and behavior-contract tests
invoke the actual executables without a wrapper that could change the input or
hide an error. Host-only framework/oracle checks need only NumPy and pytest;
ASE and calorine are imported by their users rather than unconditionally by
`conftest.py`. Optional NetCDF, MDAnalysis, OVITO, PLUMED and hardware-specific
checks retain their own prerequisites and explicit skips.

## Building `gpumd` and `nep`

```bash
cd src
make
```

This produces `src/gpumd` and `src/nep`. See `doc/installation.rst` at the repo root for full
build prerequisites.

### How the suite finds the executables

`GPUMD_COMMAND` and `NEP_COMMAND` select explicit executable paths for pytest.
`GPUMD` remains a compatible alias; conflicting overrides are rejected.
Without an override, lookup uses `src/gpumd` and `src/nep` first, then the
repository root. Before collecting tests, pytest normalizes the legacy aliases
used by the replica and spin modules. Explicitly selected missing binaries never
fall back to another executable. The regular executable fixtures require
executable files; full acceptance additionally uses `--require-executables`
to prevent missing binaries from turning required tests into skips.

Training and prediction tests use `nep`; simulation tests use `gpumd`. Standalone
validation scripts document their executable options in `--help` or their module
docstrings.

For spin validator setup and executable selection, see
[Spin validation](SPIN_VALIDATION.md).

## Running the tests

From the repository root, for complete GPU acceptance:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m pytest -q tests/pytest \
    --require-executables -rs --durations=10 \
    --basetemp="$PWD/tests/pytest/.work"
```

`-m "not slow"` explicitly omits slow tests; `-m fast` selects only the marked
subset. Neither is the full acceptance run. Inspect and report all skip reasons;
optional-feature skips do not establish coverage of those features.

The host-only checks can run on a machine without a GPU, without ASE or calorine:

```bash
python3 -m pytest -q tests/regression/test_*.py \
    tests/pytest/test_post_checks.py tests/pytest/test_pppm_checks.py \
    tests/pytest/test_framework_helpers.py \
    tests/pytest/test_behavior_contracts.py::test_contract_inventory
```

The hosted GitHub workflow runs these host checks, not GPU integration tests.

The ensemble, input-parser, measurement, model and kspace tests run
`gpumd` directly, checking exit code, error diagnostics, generated files, and
input-file integrity. Run the input-rejection tests from this directory with:

```bash
pytest -q test_ensembles.py::test_ensemble_rejection \
    test_ensembles.py::test_ensemble_option_rejection test_input_validation.py \
    test_measurement_validation.py test_model_validation.py test_kspace_validation.py
```

Two extra flags control fixture regeneration, both deliberate/manual (never automatic):

```bash
pytest --update-golden     # regenerate the frozen reference files under fixtures/golden/
pytest --dump-fixtures     # write representative run.in/model.xyz pairs into
                            # fixtures/sanitizer_inputs/, then exit without running tests --
                            # consumed by run_sanitizer_checks.sh (compute-sanitizer, run
                            # manually and separately, not part of the pytest run)
```

## Fixture layout

```
fixtures/
  models/       # NEP/qNEP/TNEP model files (nep.txt format)
  structures/   # pre-rattled structure files (extended XYZ)
  golden/       # frozen reference outputs (energy/force/virial/BEC/TNEP arrays)
  training/     # small labelled training set for the `nep` training runs, plus the script
                # that generates it
```

`fixtures/nep_spin/` contains spin models and independent reference data;
`fixtures/replica/` contains the replica fixtures.

`fixtures/sanitizer_inputs/` is generated on demand via `--dump-fixtures` above
and ignored by Git. Python and pytest caches are also ignored. These generated
files can be removed when their diagnostics are no longer needed; keep the
tracked models, structures and golden reference files.

The `generate_*.py` tools reproduce test fixtures and independent references.
Production header generators are in [Development tools](../../tools/Development/README.md).
The `validate_*.py` tools provide additional executable-level runtime and
multi-GPU checks; some are also imported by pytest tests. They are
maintained test tools and are not all run by `pytest` discovery. Their additional
dependencies are documented in the scripts.

## Numerical references and enhanced sampling

`test_potential_reference.py` checks frozen energy, force, stress, BEC and
Spin NEP reference data. `test_io_compute_commands.py` includes an independent
cubic elastic symmetry check on equilibrium SW silicon.
`test_enhanced_sampling.py` checks the distance CV, harmonic energy, force and
virial using a periodic minimum-image example with no underlying LJ force.

See the [coverage inventory](../README.md#coverage-inventory) for the
differential and independent test roles.

## NEP training losses

`test_nep_loss.py` checks the ordinary loss layout and weighted total, the optional
energy-difference loss (including unequal-size structures and a large-energy
cancellation case), linked batches, and representative invalid inputs.
The frozen numerical references, invariance checks and conservation checks
remain in their existing modules. The ordinary suite does not use a loose
mixed-precision finite-difference force check.

## Replica dynamics

`test_replica.py` holds 20 integration tests of replica dynamics, i.e. `gpumd` runs with a
`multi_replica` command, marked `slow`. The tests use the Python standard library
and pytest; pytest's shared conftest also imports NumPy:

```bash
pytest test_replica.py -q
```

The file can also be run directly, without `conftest.py`, from the repository root:

```bash
python3 tests/pytest/test_replica.py
```

Both DEBUG and release builds are supported; fixed initial seeds are not required. The tests
use the first device selected by `CUDA_VISIBLE_DEVICES`, or device `0` if that variable is unset;
multiple replicas share that GPU. For pytest, `GPUMD_COMMAND` (or `GPUMD`) selects another executable:

```bash
GPUMD_COMMAND=/path/to/gpumd CUDA_VISIBLE_DEVICES=1 pytest test_replica.py -q
```

Set `GPUMD_BASELINE` to an earlier `gpumd` executable to test REMD and PRD restarts
across builds. If unset, the restart test uses the same executable for both runs.

The tests check:

- NEP forces, energies and virials against a smooth-cutoff dimer reference in small and large boxes
- isolation between replicas in a batch and neighbor list rebuilds across periodic boundaries
- qNEP per-atom forces, energies and virials against ordinary MD
- exchange attempts at every interval for two replicas;
- alternating neighbor pairs, accepted swaps, and label mappings for four replicas;
- initial PRD correlation, unaccelerated correlation exits, discrete event clocks,
  and the lowest-index winner for simultaneous exits;
- continuation of REMD temperature mappings and exchange schedules between exchanges,
  with batching forced off and on, and restoration of PRD phases and physical clocks;
- the standard restart velocity layout and older files with `vel_natural`, both
  restoring known velocities and writing the standard layout on completion;
- rejection of unsupported restart versions and changed exchange/dephasing settings;
- qNEP Ewald/PPPM selection, inline comments, default solver, and restart validation,
  including a changed PPPM spacing;
- two concurrent qNEP replicas on the large-box path (2000-atom PbTe supercell) with
  Ewald and PPPM: repeated runs from the same checkpoint agree (with PPPM, whose charge
  spreading uses floating-point atomics, within `1e-6`), and split continuation
  preserves valid checkpoint states and step counts;
- the initial qNEP energy (Ewald and PPPM, small-box and large-box path) and the
  initial NEP energy for a model.xyz with only some species of the model, both equal
  to those of an ordinary `gpumd` run;
- single-segment dephasing syntax and the retry limit;
- representative rejection of unsupported `verbose` and `verbose_output` options in REMD and PRD;
- batched integration (forced with `GPUMD_REPLICA_BATCH=1`) reproducing the per-slot
  path (`GPUMD_REPLICA_BATCH=0`) bit for bit for REMD and PRD, on a 2000-atom triclinic
  PbTe supercell that uses the large-box NEP path;
- the automatic batching choice across replica sizes and total atom counts, the
  forced-off setting, and rejection of a `batch` keyword in `run.in`.

The four-carbon fixture in `fixtures/replica/` has a zero-energy NEP and is used to obtain
predictable exchange and event-clock behavior. It is not a physical model. Force-bearing
NEP/qNEP tests reuse the tracked PbTe examples. Continuation tests check restored states,
step counts, and method behavior; they do not require a segmented run to reproduce an
uninterrupted trajectory, exchange outcomes, or event times. RNG states are saved and
restored, but this does not establish a bitwise restart guarantee. Batch comparisons
start from the same checkpoint and retain their bitwise checks.

Tests run in isolated temporary directories and normally delete them afterwards.
Set `REPLICA_TEST_WORKDIR` to retain test directories, including outputs and
the last `run.in` and `run.log` for each case:

```bash
REPLICA_TEST_WORKDIR=/tmp/replica-checks \
  python3 tests/pytest/test_replica.py
```

A missing executable, unavailable GPU, process timeout (120 seconds per run),
or failed assertion fails the test. The suite does not modify CI and
does not cover multiple GPUs, long-time sampling accuracy, or performance.

The NPT extension of REMD uses the same `multi_replica remd` entry and is covered
by `test_remd_npt.py`.
Run `python3 tests/pytest/test_remd_npt.py` with `GPUMD` set to the candidate binary.
It checks that NPT uses the isotropic `npt_scr` syntax of ordinary MD, rejects
the other pressure-control forms and invalid pressure ladders or grids, and defaults
to the `npt_scr` pressure without a ladder. Exchange pairs and acceptance ratios in
`remd_npt_exchange.out` are compared with the documented schedule and an independent
formula on rectangular, sheared, and two-condition grids. The suite includes
strained small/large-box force and full per-atom virial comparisons against ordinary
GPUMD, nonzero-virial pressure checks after BDP and accepted temperature exchange,
nontrivial acceptance probabilities, rejection of corrupted SCR states, and repeated
continuation from the same checkpoint with box/mapping/SCR/RNG checks.
Set `GPUMD_BASELINE` to a matching upstream executable to also check that its
NVT format-5 checkpoint can be continued by the candidate without changing the
existing metadata layout or replica dynamics.
Set `REPLICA_SAMPLING=1` for ideal-gas sampling; `REPLICA_SAMPLING_STEPS` changes
its length (at least 1000000 steps). Ordinary MD reference snapshots use zero MD
time step and `dump_xyz ... precision double mass velocity force potential virial`.

## Model and MC coverage

Spin is a NEP model, not a separate test suite. Its representative frozen-reference,
training/prediction, integration, restart and minimization cases are included in
`test_potential_reference.py`, `test_nep_model_consistency.py`, `test_ensembles.py`,
`test_io_dump_commands.py` and `test_io_basic_setup.py`.

`test_mc.py` covers canonical, SGC, VCSGC and GCMC through the same public MC interface.
The default suite uses representative cases instead of exhaustive option combinations.

[Additional Spin validation](SPIN_VALIDATION.md) documents existing optional executable-level
diagnostics, device visibility checks and multi-GPU training comparisons.

## PLUMED path-integral bias tests

With a PLUMED-enabled deterministic build (`-DDEBUG`) on a GPU, run the path-integral
PLUMED regression tests with:

```bash
GPUMD_PLUMED_EXECUTABLE=/absolute/path/to/gpumd pytest --noconftest -q tests/pytest/test_plumed_path.py
```

The suite checks pulled-back bead forces, velocity kicks, centroid-virial kinetic energy,
isotropic/orthogonal/triclinic bias virials and NPT barostat response against independent
finite differences, zero-bias agreement with unmodified PIMD/RPMD/TRPMD/PIMD_SCR runs,
classical-MD and analysis-only PIMD backward compatibility, and unsupported-input guards.
