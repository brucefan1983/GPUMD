# Development tools

Optional tools for GPUMD maintainers. Run the commands below from the repository
root. These tools are not part of the automated test suite or the normal build.

## GPUNEP and CPUNEP comparison

```sh
python3 tools/Development/compare_gpunep_cpunep.py
```

This opt-in comparison uses the current GPUMD executable and the independently
maintained calorine CPUNEP evaluator, with the shared pytest fixtures. It requires
Python, NumPy, ASE, calorine, pytest and an appropriate GPU. Set `GPUMD_COMMAND`
to select the GPUMD executable. It is not a GPUMD regression-test oracle.

## Spin generated headers

The generated headers are tracked under `src/utilities/nep_spin/`. A normal
GPUMD/NEP build uses the checked-in headers directly and does not require Python,
NumPy, PyTorch, e3nn or either of these generators.

Regenerate the coefficient tables only when their definition changes. This step
requires Python, NumPy, PyTorch, e3nn and clang-format 17 on `PATH`:

```sh
python3 tools/Development/generate_spin_tables.py
```

Regenerate the MD layouts using a C++14 host compiler and clang-format 17:

```bash
set -o pipefail
workdir=$(mktemp -d)
c++ -std=c++14 -Isrc tools/Development/generate_spin_md_layouts.cpp -o "$workdir/generator" &&
    "$workdir/generator" | clang-format --style=file > "$workdir/spin_md_layouts.cuh" &&
    cp "$workdir/spin_md_layouts.cuh" src/utilities/nep_spin/spin_md_layouts.cuh
```

The generators preserve the project license and repository formatting. Review
all generated changes before committing; do not regenerate the headers as part
of ordinary compilation. Test-reference data generators remain under `tests/`.
