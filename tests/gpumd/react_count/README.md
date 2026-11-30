# `compute_react_count` regression assets

`run.sh` builds the host-only analysis core and a harness using GPUMD's actual
`Box` implementation. It checks molecular counts, event numbering across runs,
append behavior, absent and duplicate element types, disabled zero-radius
behavior, and thin or excessively subdivided periodic boxes.

The small triclinic geometry fixture is checked against a separate Python
oracle that explicitly enumerates periodic images for each atom pair. The
oracle compares the resulting bonds, coordination numbers, and molecule
formulas with the production analysis.

Run the CPU checks with:

```sh
sh tests/gpumd/react_count/run.sh
```

`run_cuda.sh` compiles the production GPUMD action and parser with `nvcc`; it
does not require a GPU device:

```sh
CUDA_HOME=/path/to/cuda sh tests/gpumd/react_count/run_cuda.sh
```

The optional `run_reference.sh` compares the 1500-frame ReaxTools combustion
assets with the bundled reference results. By default it expects a sibling
`reax_tools` checkout; pass its path explicitly when needed:

```sh
sh tests/gpumd/react_count/run_reference.sh /path/to/reax_tools
```
