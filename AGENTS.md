# GPUMD development instructions

Contributors are responsible for understanding and validating every change they submit, including AI-assisted work.

## General principles

- Follow the [contribution policy](README.md#support-and-contributions).
  Agree on scope with the maintainers and keep the PR current with `master`.
- Read the relevant code, tests and manual.
  Preserve existing commands and behavior outside the agreed scope.
  Add options only for new user choices.
- Limit shared changes to what the feature requires.
  Explain their impact and tests.
  Coordinate broader refactoring in a separate prerequisite PR.
- Preserve local edits, reference binaries and datasets.
  Keep generated files and benchmarks in separate working directories.

## Architecture

- Extend a method in its owning module.
  Give independent features their own modules.
  Reserve `Run` for orchestration and reuse existing lifecycle hooks.
- Reuse neighbor lists after checking cutoffs, periodicity, atom order and lifetime.
- Check initialization, repeated runs and cleanup.
  Extend existing I/O to restore all state needed to resume, including counters and RNG state.
- Keep NEP model details behind the training `Potential` interface.
  Share common code in `src/main_nep/common/`.
  Keep `Fitness` and `SNES` model-independent.

## Code style and GPU work

- Format each new or modified C++/CUDA source and header in full with clang-format 19 and [.clang-format](.clang-format).
- In C++ and CUDA, do not use lambdas.
  Keep comments in file headers.
  Use the project header for new files.
  Preserve copyright and license notices.
  Place references and sources before the contributor list.
- Name original implementers in source files and in headers with substantive implementations.
  Omit credits in headers with only declarations, data structures or simple accessors.
  Credit substantial changes to functionality, correctness, performance or structure in the same commit.
  Describe each contribution briefly.
  For anyone credited with `Initial implementation` in that file, keep only that entry.
- Keep mutable state private to its owner.
  Use a trailing underscore for private and protected data members.
  Keep file-local helpers `static` or in an anonymous namespace.
  Use forward declarations where possible and keep implementation-only includes in `.cu` files.
- Validate argument counts, types, ranges and combinations with shared parsers.
  Check every required read and identify the file and field or record on failure.
  Use [GPUMD error helpers](src/utilities/error.cuh) for fatal errors.
  Do not introduce C++ exceptions for error handling.
- Reuse GPU workspaces and follow existing `GPU_Vector` and `std::unique_ptr` ownership patterns.
  Avoid unnecessary transfers and synchronization.
  Use [GPU wrappers](src/utilities/gpu_macro.cuh) for shared CUDA/HIP code.
- Preserve precision, units, virial conventions, normalization and accumulation semantics.
  Remove temporary debug output and hidden switches that alter physical contributions.

## Validation

- Follow the [build instructions](doc/installation.rst).
  The CUDA and HIP Makefiles share object files.
  Clean after changing the backend, toolkit, flags or architecture.
  Check both Makefiles and CMake when adding sources or changing shared code.
  Reconfigure CMake after adding sources.
- Add or update a focused test for each new feature or fix.
  Use public interfaces and independent expectations or an accepted baseline.
  Do not expose private state for testing.
- For covered GPUMD/NEP source changes, run focused checks followed by the [full differential suite](tests/regression/README.md#acceptance-contract).
  Match baseline and candidate builds, including required `-DDEBUG` flags.
  Preserve the baseline executable, its revision, reference outputs and tolerances.
- Run [NeSK](tests/regression/nesk/README.md), [multi-GPU](tests/regression/multigpu/README.md) and [spin](tests/pytest/SPIN_VALIDATION.md) checks as applicable.
  Keep [pytest](tests/pytest/README.md) independent of differential regression.
  Run both for release validation.
- Report commands, build settings, results and any skipped or unrun checks.
  Back performance claims with comparable timings and numerical checks.

## Documentation and pull requests

- Update the manual for changes to user-facing behavior.
  Follow each program's keyword template.
  Document method extensions, auxiliary inputs and specialized outputs with the relevant commands.
  Keep shared formats in one place.
- Explain how to use the feature.
  Omit implementation details, long derivations and lists of unsupported combinations.
  Check syntax, defaults, units, examples, cross-references and index entries against the code.
- For documentation-only changes, check paths, links and the patch without rebuilding executables.
  For manual edits, follow the [HTML build](.github/workflows/documentation.yml).
- Review the full diff, run `git diff --check origin/master...HEAD` and use the [PR template](.github/pull_request_template.md).
  Keep the description concise.
