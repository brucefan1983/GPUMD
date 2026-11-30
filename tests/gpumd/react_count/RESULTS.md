# `compute_react_count` validation record

Validation run on 2026-11-30 with the CUDA 12.8 toolchain and the repository's
C++17 CMake build. The production action harness uses `nvcc` and GPUMD's
actual `Box`; it checks host-side parsing and analysis without requiring a
GPU device.

## Regression checks

```sh
sh tests/gpumd/react_count/run.sh
CUDA_HOME=/opt/miniconda3/envs/cuda128 sh tests/gpumd/react_count/run_cuda.sh
cmake --build build --target gpumd -j4
```

All three commands passed. The regressions include the independent triclinic
periodic-image oracle, zero-radius warning and output preservation, active
NEP type mapping, parser errors, periodic-box validation, and output append
behavior.

## ReaxTools reference comparison

```sh
sh tests/gpumd/react_count/run_reference.sh /mnt/d/CurrentProjects/reax_tools
```

The 1500-frame, 1500-atom combustion trajectory conserves C200/H600/O700 in
every frame. `perception reax` matches the bundled ReaxTools reference with
zero mismatches:

```text
species: 14363 keys, 0 mismatches
bond:     6407 keys, 0 mismatches
coord:   15000 keys, 0 mismatches
events:  11813 keys, 0 mismatches
RESULT: PASS
```

`perception mutual` matches all four bundled mutual-reference files exactly:

```text
species: 14206 rows, 0 differences
bond:     6369 rows, 0 differences
coord:   15000 rows, 0 differences
events:  24045 rows, 0 differences
```

The reference checks also verify per-frame atom totals, bond/coordination
consistency, and event element balance.
