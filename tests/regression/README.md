# GPUMD regression tests

This directory contains differential regression tests for the `gpumd`, `nep`, and
`nesk` executables. It compares previously accepted
executables with candidate executables and is intended to be run after source changes.

Tests of replica dynamics (`multi_replica` runs of `gpumd`) compare against
expected behavior rather than a baseline executable; they are in
[`tests/pytest/test_replica.py`](../pytest/README.md#replica-dynamics).

## Organization

| Location | Contents |
|---|---|
| `gpumd/` | 142 simulation cases and their fixtures |
| `nep/` | 24 training and prediction cases and their fixtures |
| `nesk/` | 32 NeSK training cases and 4 fixed-model prediction cases with their own comparison runner |
| `multigpu/` | Correctness and performance checks for logical and physical GPU partitions |
| `manifest.json` | Shared schema version and default timeout |
| `run_regression.py` | Shared command-line entry, execution, comparison, and reporting |
| `../common/` | Shared output checks, device selection, and independent numerical oracles |

The `gpumd/` and `nep/` directories each have their own `manifest.json`, `cases/`, and `fixtures/`.
The runner combines the manifests and executes GPUMD cases followed by NEP cases;
each case has its own fresh working directory. `package:` paths are
relative to `tests/regression/`, including the executable directory name.
The usual entry point and suite options apply to both collections.

The NeSK suite has its own runner and comparison rules. Run its 36 cases separately
using the commands in [nesk/README.md](nesk/README.md). The shared `--suite full`
command covers the 166 GPUMD/NEP differential cases.

The [multi-GPU package](multigpu/README.md) has a separate standard-library
runner for CUDA and HIP. It compares single-device calculations with logical
partitions on one GPU or physical partitions on multiple GPUs. Logical tests
use a separate `-DZHEYONG` build and select one to eight partitions per case.
The runner keeps a JSON report and preserves failed runs. Run these checks
separately from `--suite full`.

## Running the tests

The runner does not build GPUMD, infer revisions, or select a baseline. Supply
the repository root and both executables explicitly:

```bash
python3 tests/regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --baseline /path/to/gpumd_baseline \
  --candidate /path/to/gpumd_candidate \
  --baseline-nep /path/to/nep_baseline \
  --candidate-nep /path/to/nep_candidate \
  --suite full
```

The training suite can be run independently without GPUMD executable arguments:

```bash
python3 tests/regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --baseline-nep /path/to/nep_baseline \
  --candidate-nep /path/to/nep_candidate \
  --suite training
```

Paths prefixed with `repo:` in either executable's manifest are resolved below
`--repo-root`; paths prefixed with `package:` are resolved below this package.
This permits reuse of public GPUMD examples and potentials while keeping
regression-specific inputs self-contained.

## Acceptance contract

Use representative standard physical and numerical cases for differential
regression. Test input validation and unusual command ordering in pytest
when they require independent coverage, rather than adding differential
variants solely for parser corner cases.

`full` is the differential acceptance suite. It contains all 166 cases. Every
case runs for both the baseline and candidate using the same expectations.
A successful run ends with:

```text
Summary: 166 passed, 0 failed; report: reports/report-....json
```

All cases expect successful execution. Input rejection, the 25 cross-case
relations, and independent Active, MSD, NEP energy-difference and PPPM
oracles now run against the current executable in
[`tests/pytest`](../pytest/README.md#single-version-behavior-contracts).
Run both suites for complete validation.

Focused suites are diagnostic subsets only. A focused result is not a
substitute for a successful `full` run. The intended sequence after every
source change is:

1. validate the manifest;
2. build the baseline and candidate consistently;
3. run `--suite full`.

### Check the test setup with identical executables

When changing this suite or its build environment, first pass the same binary
as both baseline and candidate. This checks the shared expectations and the
numerical noise bounds without mixing in a source change:

```bash
python3 tests/regression/run_regression.py \
  --repo-root "$PWD" \
  --baseline "$PWD/src/gpumd" --candidate "$PWD/src/gpumd" \
  --baseline-nep "$PWD/src/nep" --candidate-nep "$PWD/src/nep" \
  --suite full --keep-all
```

The intended self-comparison result is 166 passing cases. A failure requires
inspecting the diagnostic or numerical delta;
using the same executable does not bypass any check or guarantee bitwise
GPU reproducibility. After self-comparison, use the accepted and candidate
executables for the normal regression run.

## Requirements and reproducible builds

- Python 3.9 or newer (the main runner requires only the standard library;
  host-side fixture and numerical-oracle tests also need NumPy and pytest);
- Linux with one available CUDA or HIP device;
- baseline and candidate built from the intended sources with identical
  compiler, backend, architecture, feature, and optimization options.

Use the last accepted executables as the baseline and the newly built executables
as the candidates. Clean the build when compiler options or optional features
change so that stale objects cannot mix configurations.

The fixed-topology `molecular` cases require `-DDEBUG` in both `gpumd`
executables for reproducible initialization. See the [focused run
command](gpumd/README.md#fixed-topology-molecular-dynamics).

The NEP training cases start from scratch and rely on deterministic SNES
initialization. Build both baseline and candidate `nep` executables with `-DDEBUG`.
The training inputs intentionally leave `nep_compile` at its default `on` value so
runtime-specialized training kernels are part of the regression path.
The package is designed for deterministic single-GPU execution. By default the runner exposes the first
device already selected by `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`, or
device `0` when neither variable is set. Use `--device` to select another
single device. The runner also sets `OMP_NUM_THREADS=1` for each process.

Reports record executable paths and SHA-256 digests, but the runner cannot
prove that two binaries used identical build options. That remains a build
requirement.

## Validate and inspect the package

Manifest validation does not start GPUMD or require executable arguments. It
does require the repository root so that every `repo:` source can be checked:

```bash
python3 tests/regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --check-manifest
```

The package self-tests verify the manifest and runner contracts:

```bash
GPUMD_REPO_ROOT=/path/to/GPUMD \
  python3 tests/regression/test_manifest.py

python3 -m pytest -q tests/regression/test_*.py
```

Use `--list` and optional shell-style case patterns to inspect a selection
without executing GPUMD:

```bash
python3 tests/regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --suite full --case 'pimd_*' --list
```

## Suites

The manifest defines 23 suites. `full` is the acceptance gate; the other
suites exist only to isolate a failure:

| Suite | Diagnostic scope |
|---|---|
| `quick` | small representative subset |
| `standard` | conventional NVE, NVT, and NPT ensembles |
| `mttk` | MTTK and pressure-coupling variants |
| `adaptive_time_step` | displacement-limited adaptive stepping for supported ensembles |
| `heat` | heat transport and two-temperature workflows |
| `pimd` | PIMD, RPMD, TRPMD, bead state, and bead output |
| `special` | MSST, NPHug, and moving-wall ensembles |
| `ti` | thermodynamic-integration variants |
| `lifecycle` | multiple runs and setting propagation or cleanup |
| `parser` | lexical parsing and top-level token handling |
| `parsing_validation` | accepted late settings and representative MSD options |
| `actions` | Action parsing, ordering, state, and output |
| `molecular` | four-site carbon chain, SPC/Fw water with PPPM, and a harmonic improper across a periodic boundary |
| `potential` | potential setup, transitions, and consumers |
| `snapshot` | supported commands that inspect later input settings |
| `state` | cross-run state propagation and reset |
| `first_step_init` | initialization exercised by the first integration step |
| `static` | non-dynamics calculations |
| `transport` | transport measurements |
| `training` | NEP, qNEP, vdW, charge-vdW, and tensorial-NEP training paths |
| `prediction` | NEP prediction from an existing model over multiple batches |
| `pppm` | spacing, mesh sizing, resource lifecycle, and related existing qNEP cases |
| `full` | all differential cases |

For example, a focused rerun may help diagnose a full-suite failure:

```bash
python3 tests/regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --baseline /path/to/gpumd_baseline \
  --candidate /path/to/gpumd_candidate \
  --suite lifecycle --case '*two_runs*' \
  --keep-all
```

See [gpumd/CONTRACT_SUITES.md](gpumd/CONTRACT_SUITES.md) for the corresponding
single-version correctness checks and representative differential cases.

## Execution and comparison contract

Every selected case starts the matching program's baseline once and candidate once in
separate fresh working directories. The runner does not repeatedly execute a
binary to establish self-repeatability. Both roles use the same expected exit
code, diagnostics, output inventory and functional checks. All cases compare
the two runs. Version-specific expectations and switches that disable a role
or its result comparison are not supported. See [gpumd/PPPM.md](gpumd/PPPM.md) for PPPM
checks and numerical bounds.

Cases default to `program: gpumd`. Training and prediction cases declare
`program: nep`, which causes the runner to stage their input as `nep.in` and select the NEP executable
pair. GPUMD cases continue to use `run.in` and the original executable pair.
The model-coverage training inputs are deliberately minimal: model type, batch size, 10 generations,
`output_interval 10`, and only model-selection keywords that are required to enter
qNEP, vdW, charge-vdW, dipole, or polarizability paths. `loss.out`, `nep.txt`, and
`nep.restart` are byte-exact regression outputs.

The energy-difference case adds `lambda_d 0.1` and uses `output_interval 1`.
Four PbTe structures carry `name` labels; their physical data are unchanged.
Two weighted energy differences occupy two of the three training batches, leaving
one batch without a combination. The same structures also serve as the test set
to exercise reporting. The independent batch-loss oracle is checked in pytest.
Test-set prediction files are compared here; only `force_test.out` uses the
force-rounding bounds described below.

The prediction case reuses the fixed model from `examples/nep_prediction/nep.txt`
and the PbTe training fixture, split into three batches. It compares
`energy_train.out`, `virial_train.out`, and `stress_train.out` byte for byte.
`force_train.out` uses `rtol = 1e-5` and `atol = 2e-7` eV/angstrom because
prediction accumulates forces with single-precision atomics and writes six
significant digits with `%g`. The absolute bound covers cancellation near zero;
the relative bound allows last-digit rounding changes. The staged `nep.txt` must
remain unchanged, and training outputs such as `loss.out` or `nep.restart` are
not permitted.

Comparison is deliberately strict:

- the generated-file inventory must exactly match the manifest;
- ordinary generated files are compared byte for byte;
- `stdout` is compared after removing the version banner and declared timing
  and speed metadata, including NVRTC compilation time, identically on both
  sides. JIT configuration and PPPM mesh lines remain in the comparison;
- `stderr` is compared after removing only internal source-file and source-line
  locations;
- missing, unexpected, empty, or unauthorized modified files fail the case.

A non-byte comparison must be declared for the individual output in the
case's `comparisons` mapping and include a narrow reason. There is no global
floating-point tolerance and no output sorting. Text mismatches produce a
unified diff; binary mismatches identify the first differing byte. UTF-8 text
outputs fail if they contain NaN, infinity, or an overflowing numeric token,
including under exact-byte mode.

The manifest uses per-output tolerances for qNEP quantities affected by
unordered single-precision GPU accumulation. The comparator still requires
identical token counts, token order, and nonnumeric text, and rejects
non-finite or overflowing values.

PPPM bounds are calibrated on the same mesh. qNEP comparisons use absolute
bounds except for `thermo.out` in `qnep_pppm_future_bec`. For that file,
`abs(a - b) <= max(5e-7, 2e-10 * max(abs(a), abs(b)))` accounts for the scale of
the total energy while keeping a tight bound on stress. BEC and DPDT retain
their separate absolute bounds.
These bounds must be checked by self-comparison on the target GPU. Other
outputs remain byte-exact unless their manifest entry explicitly says otherwise.

Independent physical and numerical checks run in pytest. Their tolerances
are separate from, and do not relax, the baseline/candidate comparison bounds.

Inputs and staged fixtures are hashed before and after execution. A case that
intentionally rewrites an input must declare it in `mutable_inputs`.
Unexpected mutation or deletion fails the case. Declared mutable inputs are
also compared byte for byte between baseline and candidate after execution.

### Single-version behavior contracts

The former cross-case relations and numerical post-check declarations now
live in `tests/pytest/contract_cases.py`. The pytest tests run each required
case once with the current executable and evaluate the unchanged oracles.
The differential manifest and runner no longer support input rejection,
relations, or semantic post-checks. The shared validators and numerical
comparators live in `tests/common/`. The correctness-oracle self-tests live in
`tests/pytest/test_post_checks.py` and `tests/pytest/test_pppm_checks.py`.
Schema-v2 reports retain empty relation fields for compatibility with existing
report readers; no relation evaluation is performed by the runner.

Captured `stdout` and `stderr` are stored in runner-private directories outside
the GPUMD working directory. Therefore an executable-created file literally
named `stdout.txt` or `stderr.txt` remains visible as an undeclared output.

## Input styles

Every GPUMD manifest case declares one of two input styles:

- `canonical` follows the recommended layout: comments and blank lines,
  optional `replicate` as the first effective command, a contiguous potential
  block, optional global initialization commands, and run blocks beginning
  with `ensemble` and ending with `run`;
- `compatibility` exercises a supported noncanonical order, such as `fix`,
  `move`, `deform`, or an Action before `ensemble`.

The runner retains support for `intentional_invalid` during the framework
cleanup, but no current manifest case uses it.

The style annotation validates test data; it does not alter parsing. An
`ensemble` is the recommended beginning of a run block but is not a collection
boundary. Pending non-immediate settings are consumed by the next `run`, and
compatibility cases preserve that supported behavior.

For canonical and compatibility inputs, `replicate`, when present, is the
first effective command. Comments and blank lines may precede it. `dftd3`,
`kspace` and `velocity` may each occur at most once. Declare all potentials
before the first `minimize` or `run`. Canonical inputs keep a contiguous
potential block. Place `velocity` before `velocity_ramp`, `correct_velocity`,
`change_box`, `add_random_force`, `minimize`, `ensemble` and `run`.

## Reports and retained work

Machine-readable reports are written below:

```text
tests/regression/reports/
```

Each report records the selected cases, results, durations, executable
metadata, and staged/generated file hashes. `manifest_sha256` identifies the
combined manifest data; `manifest_files` records the SHA-256 of each of the
three source JSON files. Failed work directories are
retained below:

```text
tests/regression/.work/<run-id>/
```

Passing directories are normally removed after their hashes have been
recorded. Before each actual regression run, any previous
`.work` tree is removed, so retained work from at most the current run remains.
Add `--keep-all` to retain all baseline and candidate directories for that run.
Inspect the report and retained files before changing an expected output,
tolerance, or normalization rule.

## Coverage and known gaps

The package covers every accepted `ensemble` keyword and representative NVE,
NVT, NPT, MTTK, adaptive-step, heat-transport, path-integral,
thermodynamic-integration, and moving-wall workflows. It also covers parser
validation, multiple-run lifecycle, immediate commands, Action ordering,
potential selection and transitions, output append/overwrite behavior,
deposition, minimization, phonons, and deterministic neighbor-search edge
cases. Transport and structural measurements include DOS, SDC, MSD, RDF, ADF,
HAC, HNEMD, SHC, and viscosity, including coexistence of multiple measurement
modules. Both fully periodic and common two-dimensional `T T F` boundary
conditions are exercised.

Potential coverage includes EAM, Tersoff, NEP89, multiple NEPs,
temperature-dependent NEP, qNEP Ewald/PPPM with charge and BEC consumers, and
three hybrid ILP paths. Additional cases exercise RDF/angular RDF, active
learning, auxiliary observers, averaged NEP dynamics, dipole and polarizability response
dumps, fixed/moving atoms, and electric-field consumers. Representative
outputs are compared between baseline and candidate; interval, threshold,
output-field, side-effect and independent numerical oracles are checked in
pytest. No historical hardcoded response or free-energy values are used.
Coverage is recorded through generic `covers` tags rather than inferred from
case names.

This is a regression gate, not an exhaustive validation of every GPUMD build
configuration or potential family. Optional NetCDF paths are not
covered by executable-level cases. Other optional or normally disabled
potential implementations require separate coverage before making claims
about them.
