# NEP partition tests on one GPU

Both builds use the same NEP implementation on one physical GPU. The ordinary
build (`Single`) supplies the one-partition reference. The daily and stage
suites run the `-DZHEYONG` build with 1, 2, 3, 4 or 8 logical partitions.
They require Linux with CUDA or HIP and the Python 3.9+ standard library.

## Run

For a partition comparison, build both executables from the same sources with
matching backend, architecture and optimization options.

| Executable | Compile options |
|---|---|
| `src/gpumd` | `-DDEBUG` |
| `src_multigpu/gpumd` | `-DDEBUG -DZHEYONG` |

`src_multigpu` can be a copy of `src`. Keep its sources in sync when applying
patches, and clean/rebuild after changing compile flags. The runner prints
both executable paths and SHA256 hashes, then verifies the expected NEP path
from each process log. It does not build or modify either executable.

Run the daily checks from the repository root.

```sh
python3 -B tests/regression/multigpu/run_tests.py
```

All MD runs use a 0.5 fs time step. A fixed-coordinate force evaluation uses
`time_step 0` and `run 1`. The daily and stage suites choose a partition
count for each case and stop at the first failure. Both exclude performance
tests. The runner clears inherited `GPUMD_ZHEYONG_PARTITIONS` and exercises
the compiled default for three partitions.

### Daily checks

| Case | P | Steps per path |
|---|---:|---:|
| Cu, full domain | 1 | 100 |
| Water with internal and periodic crossings | 2 | 100 |
| Cu/Ni/Al in a tilted box, y | 3 | 100 |
| NVT, z | 4 | 100 |
| NPT, automatic axis | 8 | 100 |
| Partial PBC | 2 | 20 |
| Empty partition activation | 3 | 10 |
| Slab crossings, z and x | 4 and 8 respectively | 10 each |
| Separate crossings of the center and outer ghost boundaries | 2 | 10 each |
| Cross-boundary ZBL and temperature-dependent NEP | 2 | 10 each |
| Grid growth and shrinkage across runs | 3 | 5 + 10 + 5 |
| Continuation from the same restart file | 3 | 20 |
| Two distinct Cu models, x and z | 1 and 2 | Direct sum at P = 1, fixed sums in both orders, average and 3-step sum at P = 2 |

The 16 cases start 39 GPUMD processes on a full pass. Both partition counts
reuse the same ordinary single-model references for per-atom energies, forces
and all nine virial components. Each model must report the requested partition
count and device in the partitioned build. In the three-step sum test the first
atom must cross the x partition boundary in the first step. Compare positions,
velocities, energies, forces and virials with the ordinary two-model sum
at every step.

The NEP89 slab cases use 3.5 angstrom bins, with eight bins in the
narrowest slab. They exercise internal and periodic crossings within the
skin. In the two growth cases a Cu atom moves about 0.06 angstrom per step.
It crosses the 7 or 14 angstrom ghost boundary and passes the half-skin
displacement between steps 5 and 10. The reported counts describe the
sampled geometry. The CUDA tests check the actual buffer capacities.

Water uses 4,032 atoms and a sample every 10 steps. At step 10 compare all
per-atom fields. Continue checking positions,
velocities, periodic images, thermodynamics, per-frame sums and energy drift.
At step 100 evaluate ordinary NEP on the partitioned restart coordinates to
compare energy, force and all nine virial components at identical geometry.
The partitioned and ordinary trajectories can separate over time.

### Stage checks

```sh
python3 -B tests/regression/multigpu/run_tests.py --mode stage
```

| Case | P | Check |
|---|---:|---|
| Cu NVE | 4 | 1,000 steps |
| Water NVE | 8 | 1,000 steps |
| Water migration | 3 | 10,000 steps (5 ps), ten trajectory samples |
| One fixed 16,128-atom water configuration | 1, 2, 3, 4, 8 | One ordinary reference shared across all five counts |

For NVE check the total energy per atom every 10 steps against the first
sample on each path. The first sampled energies must also agree. The 5 ps
test checks identity, periodic images, physical sums and observed internal
and periodic crossings in every 1,000-step interval. It uses energy
conservation instead of component-wise agreement of independent long trajectories.

### Optional diagnostics

```sh
python3 -B tests/regression/multigpu/run_tests.py --mode correctness --partitions 3
python3 -B tests/regression/multigpu/run_tests.py --mode performance --partitions 3
```

Use `--mode correctness` to run the separate 20-check suite for a particular
partition count or a list of counts. The default count for these diagnostics
is 3. Use `--mode all` for correctness followed by performance. Each count
has a fresh directory. A failure at any count gives a nonzero exit status.

With `--partitions 1`, both builds run NEP on the entire domain without
interpartition ghosts. They preserve the original atom order and accumulate
directly into the caller's output on the default stream. This checks that
explicitly selecting one partition reproduces the ordinary build's results.
The runner expects `Using 1 logical NEP partition on GPU 0.` only in the
`-DZHEYONG` log.

For a direct run outside the suite, the `-DZHEYONG` build accepts
`GPUMD_ZHEYONG_PARTITIONS` from 1 to 16 in decimal without leading zeros.
For example, run `GPUMD_ZHEYONG_PARTITIONS=8 /path/to/gpumd` in a case
directory. Ordinary builds ignore this variable. With multiple partitions,
each uses a separate stream and buffers on visible device 0. The slicing
direction must be periodic and provide at least eight bins per partition.
For one partition, the partial-PBC case deliberately selects the nonperiodic
y direction (one bin). For NEP89, eight partitions need a thickness of at
least 224 angstroms along the slicing direction.

For large boxes the partition map and the sorted candidate lists share a
fixed 1 angstrom skin. The bin width is half the sum of the maximum radial
cutoff and the skin. Atom ownership stays fixed between rebuilds. Each force
evaluation filters candidates using the current positions and element types.

If any periodic thickness is at most twice the sum of the maximum radial
cutoff and the skin, NEP requires one partition and uses explicit periodic
images. No thickness may then exceed ten times the maximum radial cutoff,
including in nonperiodic directions. DFT-D3 requires one partition and uses
its own cutoffs.
With one partition, NEP also writes `neighbor.out`.

In both builds, auxiliary short-range NEP models for `active`,
`dump_observer` and `ensemble ti_nep` always use one partition, even when
the primary model uses multiple logical partitions on the same GPU.

For AMD, add `--backend hip`. Use `--device 0` to explicitly select one device;
the default is the first inherited CUDA/HIP visible device, or device 0.
Optional `--single` and `--zheyong` override the executable paths.
For a comparison across revisions, point `--single` at a compatible ordinary
executable from an earlier revision.
`--timeout` sets the per-process limit in seconds (default 900).

All inputs, outputs and logs live in a temporary directory, removed on success,
failure or interruption. Nothing is written to the repository. Results appear
only on screen: per-case correctness, numerical failure details or the last
25 process-log lines on execution failure, and the performance table.

## Slab layout on the CPU

Run the layout checks from the repository root with a C++14 host compiler.
They require no CUDA or HIP installation.

```sh
(
    set -e
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    c++ -std=c++14 -O2 -Isrc tests/regression/multigpu/test_partition_layout.cpp -o "$work/layout"
    "$work/layout"
)
```

The test enumerates cell-list slots for all three axes and 1 to 16 partitions.
It checks the owner of every bin, the owned and ghost ranges, periodic
wraparound, empty partitions and the original atom order for one partition.
The GPU checks below compare the resulting physical quantities.

## Partition transfers on one GPU

This independent check uses four partitions and a shuffled cell list. It
compares atom types and double-precision coordinates with hand-enumerated
owned and ghost IDs, including periodic wraparound and a partition with no
owners. It uses different strides for positions, results and staging. Two
successive collections must add only owned contributions to all 13 output
components, starting from nonzero values.

Run from the repository root with assertions enabled. Use the same target
architecture as your GPUMD build. For HIP, use `hipcc -std=c++17 -DUSE_HIP`
with the corresponding `--offload-arch` flag.

```sh
(
    set -e
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    nvcc -std=c++14 -O3 -arch=sm_89 -Isrc \
        tests/regression/multigpu/test_partition_transfer.cu \
        src/force/partition/transfer.cu -o "$work/transfer"
    "$work/transfer"
)
```

## Partition cell lists on one GPU

Check the cell counts, exclusive prefix sums and per-cell sets of atom IDs
against hand-numbered cells along x, y and z. Atoms in a cell may be inserted
in any order. The test reuses one stream and scan workspace for a full box and
a wrapped slab. It checks padded double-precision coordinates, a position just
below a bin boundary, more cells than atoms, growth and an empty input. The
global atom mapping must survive all local rebuilds.

Run from the repository root with assertions enabled and your GPU architecture.

```sh
(
    set -e
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    nvcc -std=c++14 -O3 -arch=sm_89 -Isrc \
        tests/regression/multigpu/test_partition_cell_list.cu \
        src/force/partition/cell_list.cu src/utilities/gpu_scan.cu -o "$work/cells"
    "$work/cells"
)
```

## Partition preparation on one GPU

Check three uneven slabs against explicit global atom IDs in owned-first
order, including both inner and outer ghosts. The first slab starts with
only ghosts and gains owned atoms as the box grows and an atom crosses the
periodic boundary. Two maps use different axes and halo widths on the same
stream. Rebuilding one must preserve the other's global cell order. The second
test checks direct accumulation, independent capacity growth and activation
using a sum of neighboring atom labels. It also switches one partition object
from x to z and back to x, checks stream and buffer reuse, and verifies that
the automatic axis remains fixed for the first model when the box changes.

Run from the repository root with assertions enabled and your GPU architecture.

```sh
(
    set -e
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    nvcc -std=c++14 -O3 -arch=sm_89 -Isrc \
        tests/regression/multigpu/test_atom_partitioner.cu \
        src/force/partition/*.cu src/model/box.cu src/force/neighbor.cu \
        src/utilities/gpu_scan.cu -lcufft -o "$work/partitioner"
    "$work/partitioner"
    nvcc -std=c++14 -O3 -arch=sm_89 -Isrc \
        tests/regression/multigpu/test_partition_executor.cu \
        src/force/partition/*.cu src/model/box.cu src/force/neighbor.cu \
        src/utilities/gpu_scan.cu -lcufft -o "$work/partition"
    "$work/partition"
)
```

## Optional correctness sweep

Each row shows independent checks of the ordinary and partitioned paths,
followed by their numerical comparison. A complete pass per count is **20/20**
with 18 cases and one repeatability check for each path. Missing output, non-finite values,
wrong partition counts, errors or skipped comparisons cannot pass.

| Cases | Coverage |
|---|---|
| `axis_x`, `axis_y`, `axis_z`, `auto` | Explicit/automatic partition direction; shuffled atom order |
| `triclinic`, `partial_pbc` | Skewed box and nonperiodic y |
| `alloy` | Cu/Ni/Al element mapping |
| `nonuniform`, `empty`, `migration` | Uneven density, vacant regions, periodic crossings and, for P > 1, empty partitions and internal slab crossings |
| `nvt`, `npt` | Berendsen temperature/pressure coupling |
| `multi_run`, `append`, `restart` | Output lifecycle, valid orthogonal box change, shared real restart |
| `water` | Short liquid-water trajectory |
| `energy_solid`, `energy_water` | 100-step NVE drift checks |

Ordinary cases run 10 steps; multiple-run, append and repeatability controls
use at most 20 steps per path. Energy checks run 100 steps (50 fs) per system and cover short-time energy conservation.

Checks include atom identity/order, XYZ metadata, frame counts and times,
selected groups, restart contents, energy/virial sums and kinetic energy.
Positions, velocities, forces, per-atom energies, virials and thermodynamics
are compared with fixed bounds in `checks.py` (`TOLERANCES`):
per-atom potential `atol=5e-5` eV, force
`atol=5e-4` eV/angstrom with `rtol=2e-5`, for example. Failures show maximum
and RMS error, tolerances and the number of values outside the bounds.

In the optional sweep with P partitions, FCC Cu has 3,072 × P atoms except in the sparse cases.
The migration case uses 10 steps of 0.5 fs and must cross the periodic
boundary. With multiple partitions, it must also cross an internal slab
boundary. Water has 2,016 × P atoms from the existing
[63-atom liquid-water MD snapshot](../../pytest/fixtures/structures/water-nat63-from-md.xyz).
Fixed velocities, shuffled IDs and tiny unique mass offsets make these
numerical test fixtures. No melting/equilibration stage is run; the water
snapshot is not claimed to be equilibrated under NEP89.

The potential is referenced directly from
[NEP89](../../../potentials/nep/nep89_20250409/nep89_20250409.txt).
No duplicate potential or water data is included.

## Performance

Only two large workloads are measured:

| System | Atoms | NVE time step |
|---|---:|---:|
| Cu solid | 1,105,920 | 0.5 fs |
| Liquid water | 1,102,248 | 0.5 fs |

For eight partitions the water replication changes from 27 × 18 × 36 to
36 × 18 × 27 to satisfy the minimum thickness. Compare the two executables
at the same partition count, since the box shape changes at eight.

Each path runs three fresh processes per workload, alternating execution order.
Each process has 10 warmup steps and **100 measured steps**. The last measured
step writes one thermo row, synchronizing GPU work before GPUMD stops its
timer; this small output cost is included in both rates. No trajectory is
written. Throughput comes from the measured run and is checked against
`atoms * 100 / elapsed`.

The screen table shows both arithmetic mean throughputs in **atom-step/s**,
the ratio **ZHEYONG / single**, and both sample CVs in percent. There is no
speedup pass/fail threshold. `Performance: COMPLETE` requires every sample
to finish and pass the timing/finite-output checks. If a later workload fails,
the table still shows any fully completed workload; partial groups have no mean.

In `all` mode, correctness must pass before performance starts. Performance-only
mode runs a small preflight pair and explicitly reports full correctness as
`NOT_RUN`. These are single-device partition tests; they do not measure physical
multi-GPU scaling, communication or efficiency. The package remains separate
from the ordinary GPUMD/NEP differential suite and is not required for every PR.

## Test the Python tools

```sh
python3 -B tests/regression/multigpu/test_tools.py
```

These CPU checks cover parsing, independent numerical checks, controller
failures/cleanup and performance arithmetic. They do not validate GPU physics.

## Direct Ewald on logical devices

The fixed-charge test links only `src/force/ewald.cu` and
`tests/regression/multigpu/test_ewald_partition.cu`. It checks logical
partitions on GPU 0, including empty reciprocal intervals, box changes,
dispersion self energy and charge and amplitude finite differences.

Use `--mode qnep --partitions 2 3 4`, `--mode qnep-md` and `--mode vdw`
for end-to-end checks. The staged Ewald log must contain `split=k`.
The original single-device solver accumulates charge energy and charge
derivatives in FP32. For long wave-vector lists its summation error alone
can exceed the fixed-frame energy tolerance. For these three suites supply
a separate serial reference via `--single`. From a clean copy of the
pre-partition source, generate its Ewald translation unit with

```sh
python3 -B tests/regression/multigpu/ewald_reference.py promote \
  /path/to/original/src/force/ewald.cu /tmp/ewald-reference.cu
```

Compile that file with the original build flags and include directories
`src` and `src/force` of the original tree. Relink the original GPUMD
objects with this object replacing `force/ewald.o`. Only the two serial
accumulators change. The reference does not use wave-vector partitioning.
Run the fixed-frame mode with `--workdir` and check its saved outputs with

```sh
python3 -B tests/regression/multigpu/ewald_reference.py audit \
  /path/to/fixed-workdir /path/to/original-gpumd /path/to/ordinary-candidate
```

The audit compares both ordinary executables with the existing tolerances
and checks partitioned charges, forces and virials against the original.
It also reports the raw energy differences from the original FP32 sum.
Use the unchanged original executable for ordinary regression and PPPM.

## Classical potentials and CUDA units on a single GPU

Use a clean ordinary CUDA build with assertions enabled in `src/`. Keep the
reference and logical executables separate. Match the CUDA architecture,
optimization and DEBUG flags. The logical executable also needs `-DZHEYONG`.
For a cross-revision comparison, set `BASE` to an independent GPUMD source
tree with an ordinary single-device executable and the original serial
PPPM and Ewald algorithms. Choose a new output directory for each run.

```sh
out=$(mktemp -d)
python3 -B tests/regression/multigpu/classical.py \
    --baseline "$BASE/src/gpumd" --single src/gpumd --logical src_multigpu/gpumd \
    --device 0 --output "$out/classical"
CUDA_VISIBLE_DEVICES=0 python3 -B tests/regression/multigpu/cuda_units.py \
    --baseline "$BASE" --arch sm_89 --jobs 8 --output "$out/units"
```

The first command compares LJ, Tersoff 1988 and 1989, SW, EAM Zhou and
Dai, EAM/alloy and ADP on identical perturbed structures. Each has two
occupied x partitions with interacting atoms across their common boundary.
It checks energies, forces and all nine virial components in original atom
order. Omit `--baseline` for a same-revision partition check. MEAM has a
separate driver in `meam.py`.

The second command reuses the ordinary CUDA object files from `src/` and
builds the 11 independent GPU tests. It recompiles the serial reference
sources with the candidate utility headers to keep the device vector
layout consistent. It saves build commands, digests and individual logs.
Run the CPU layout and Python tool checks separately.
