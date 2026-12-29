# GPU partition tests

Run from the repository root on Linux with Python 3.9 or later. These tests use
the standard library and repository fixtures. The commands below run independently
of pytest and the differential regression suite.

## Prepare the executables

The ordinary build supplies the one-device reference and every physical run.
A logical run uses a second build with `-DZHEYONG` and places every partition on
the first selected GPU. Both builds need `-DDEBUG` for repeatable random seeds.
Use the same revision, backend, architecture and optimization options for both.

This CUDA example builds in fresh directories. Set `arch` to match the GPUs.
A physical-only machine can omit the two commands for the logical build.

```sh
suite=tests/regression/multigpu
results=$(mktemp -d)
arch=sm_89
git archive HEAD src | tar -x -C "$results"
cp -R "$results/src" "$results/logical"
make -C "$results/src" -j4 gpumd CUDA_ARCH="-arch=$arch -DDEBUG"
make -C "$results/logical" -j4 gpumd CUDA_ARCH="-arch=$arch -DDEBUG -DZHEYONG"
```

With existing builds, pass their paths to `--single` and `--zheyong`.
The defaults are `src/gpumd` and `src_multigpu/gpumd`. The ordinary build
also follows `GPUMD_COMMAND` and `GPUMD`. The runner rejects identical binaries
when logical partitions are requested.

## Correctness

List cases and test the Python tools without GPU hardware or executables.

```sh
python3 -B "$suite/run_tests.py" --list
python3 -B "$suite/test_tools.py"
```

Run the full logical suite on one GPU. The default matrix includes P=1
and distributed runs with P=2 through 8. Use `--mode quick` for a short run.
The spelling `--mode full` selects the same cases as `--mode correctness`.

```sh
python3 -B "$suite/run_tests.py" --mode correctness --execution logical --devices 0 \
  --single "$results/src/gpumd" --zheyong "$results/logical/gpumd" \
  --work-dir "$results" --report "$results/logical.json"
```

On a physical allocation, select two through eight devices in runtime order.
The runner exposes the first P devices to each physical process. It caps
each case's default counts at the size of the allocation and removes duplicates.
The reference always sees the first device. With both builds available, use
`--execution both` and add `--zheyong "$results/logical/gpumd"` for direct
logical versus physical comparisons at matching P.

```sh
devices=0,1
python3 -B "$suite/run_tests.py" --mode correctness --execution physical --devices "$devices" \
  --single "$results/src/gpumd" --work-dir "$results" --report "$results/physical.json"
```

Without `--devices`, the runner inherits `CUDA_VISIBLE_DEVICES` or
`HIP_VISIBLE_DEVICES` with `--backend hip`, falling back to device 0.
Physical and combined modes require at least two selected devices.
Any explicit request for more physical partitions than selected GPUs fails.
Only logical processes receive `GPUMD_ZHEYONG_PARTITIONS`.

Use comma-separated names to select cases or groups. Filters replace the
quick subset and automatically include required controls. An explicit
`--partitions` list overrides the default counts subject to each case's
bounds. Some cases require exactly two partitions. Prefer the default
matrix for full coverage.

```sh
python3 -B "$suite/run_tests.py" --group geometry --partitions 2,3,8 \
  --single "$results/src/gpumd" --zheyong "$results/logical/gpumd"
python3 -B "$suite/run_tests.py" --case qnep1_pppm_derivative --partitions 3 --keep \
  --single "$results/src/gpumd" --zheyong "$results/logical/gpumd"
```

Use `--features long,netcdf,plumed` to enable optional checks supported by
the builds. The long test runs 1000 NVE steps with a silicon potential.
NetCDF requires `-DUSE_NETCDF` and `ncdump`. PLUMED requires `-DUSE_PLUMED`
and a configured PLUMED installation.

| Group | Checks |
|---|---|
| `partition` | Automatic and explicit x, y and z directions, shuffled atom order, selected groups |
| `nep89` | Solids, alloys, liquid water, skewed and partially periodic boxes, empty partitions, migration, multiple runs, append, restart and NVE drift |
| `geometry` | Open axes, eight-cell limit, box resize, atoms outside open faces, periodic images, empty partitions receiving atoms, indirect NEP forces |
| `potentials` | NEP variants, temperature and ordinary NEP in both orders, sums and averages, D3, LJ, EAM, ADP, MEAM, SW, Tersoff and ILP |
| `advanced` | FCP, ReaxFF, charge equilibration, molecular topologies and bonds across partitions, sparse grids, PPPM and Ewald |
| `long_range` | qNEP and vdW, charge neutrality, Born effective charges, finite-difference forces, PPPM, Ewald, slabs, mixed potential order and neighbor overflow |
| `spin` | Spin FIRE, fixed groups, fields, ZBL, TSPIN, SIB, GLSD, continuation and restart |
| `auxiliary` | Active learning, observers, dipoles, polarizability, extrapolation and auxiliary cutoffs |
| `integrators` | Thermostats and barostats, walls, shocks, heat baths, moving groups, minimization, time steps, QTB and TTM |
| `ti` | Thermodynamic integration, spring constants, switching, multiple models and analytic dimer checks |
| `measurements` | Transport, structure, profiles, external actions, enhanced sampling, coarse graining and modal projections |
| `dispatch` | Single-device fallback reasons and outputs, consistent axes and independent replica allocation |
| `errors` | Invalid commands and partition counts, conflicting axes and radial/angular neighbor overflow |

The runner checks each positive trajectory independently and compares it
with the ordinary result for the same input hash. Checks cover output
shape, finite values, atom identity, thermo and frame consistency, and
selected controls. The replica case verifies scheduling and the temperature
ladder independently. Restart checks compare each target's continuation
against a continuous run. The NVE cases check energy drift and compare the
first sampled total energy per atom. Field tolerances are in `checks.py`.
Cases may define per-output tolerances. `--repeats` controls marked
repeatability checks and defaults to two runs.

Rejection cases require the expected input error. Distributed overflow cases
also require a valid partition and a count exceeding the model limit. A mixed
case exceeds both models' limits and checks that the first error survives.
Fallback cases verify the exact reason for running on GPU 0. Distributed
physical cases require the requested device count, partition count, direction
and every directed peer-access pair. The report distinguishes `can` and
`cannot` links. Peer capability alone does not establish which path each copy
took. Logical runs cannot exercise inter-device copies.

## Performance

Use the same builds. Run either command independently of the full suite.
Logical timing measures partition overhead on one GPU. Only physical timing
measures scaling across GPUs.

```sh
python3 -B "$suite/run_tests.py" --mode performance --execution logical --devices 0 \
  --single "$results/src/gpumd" --zheyong "$results/logical/gpumd" \
  --work-dir "$results" --report "$results/performance-logical.json"
python3 -B "$suite/run_tests.py" --mode performance --execution physical --devices "$devices" \
  --single "$results/src/gpumd" --work-dir "$results" --report "$results/performance-physical.json"
```

Performance mode first checks a short silicon trajectory on each requested
target. Use `--mode all` for full correctness before benchmarking. Select
`--phase solid`, `--phase water` or both (default). Default logical counts
are 2, 3, 4 and 8. The physical default covers every count from 2 through
the size of the allocation. Use `--partitions 2,4` to select specific counts.

Both systems use NEP89. The solid has 1,105,920 Cu atoms at 0.5 fs and the
liquid has 1,102,248 water atoms at 0.25 fs. Each fresh process runs 10 warmup
steps and 100 measured NVE steps with a final thermo sample. Three samples
alternate execution order. The runner verifies the measured rate against
atom count and elapsed time. It reports mean atom-steps per second, sample
coefficient of variation in percent and ratio to the single-device mean.
Physical rows include speedup and parallel efficiency (speedup divided by P).
A performance pass verifies valid measurements. There is no speedup threshold.

On CUDA, `nvidia-smi` polls the GPUMD process about twice a second throughout
each launch. `peak_mib` records the largest reading for each GPU UUID across
all repeats. Sampling may miss short peaks and can affect timing. Missing
tools, unsupported drivers, missing devices or inconsistent UUID sets leave
the aggregate peak null. The console prints `UNAVAILABLE` and the JSON
retains each sample's status and readings. HIP memory sampling is unavailable.

## Results

The final line reports PASS, FAIL or ERROR. Failures return a nonzero exit
status and preserve the run directory. Successful runs remove it unless
`--keep` is set. Use `--fail-fast` to stop at the first incorrect result.
The default timeout is 900 seconds per process, adjustable with `--timeout`.
There are no automatic retries.

The JSON report records the revision, executable and input hashes, devices,
skip reasons, timings, comparison metrics and failures. `summary` counts
correctness checks, including benchmark preflight checks. `performance_summary`
counts individual benchmark samples including the single-device reference.
`NOT_RUN` counts planned work left incomplete. Optional and inapplicable cases
appear under `skipped`. The default report path is next to the temporary run
directory. Use a distinct `--report` for each run.
