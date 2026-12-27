# GPUMD partition tests

This opt-in suite uses Python 3.9+ and the standard library on Linux. It uses
models and fixtures already in the repository. It runs separately from
the differential regression suite and pytest. Run commands from the repository root.

## Builds and device selection

Build from the same sources with the same backend, architecture and optimization
flags. Use clean, separate build directories when changing flags.

| Role | Default executable | Required flags | Visible devices |
|---|---|---|---|
| Reference | `src/gpumd` | `-DDEBUG` | First selected device |
| Logical partitions | `src_multigpu/gpumd` | `-DDEBUG -DZHEYONG` | First selected device |
| Physical partitions | Reference executable | `-DDEBUG` | First P selected devices |

Use `--single` and `--zheyong` for alternative paths. The ordinary executable
also follows the common `GPUMD_COMMAND` and `GPUMD` settings. Physical runs
need only the ordinary executable. The runner sets `GPUMD_ZHEYONG_PARTITIONS`
only for logical processes. It takes the ordered device list from
`CUDA_VISIBLE_DEVICES`, or `HIP_VISIBLE_DEVICES` with `--backend hip`, and falls
back to device 0. Use `--devices 3,1` to override the list.

## Run

List the catalogue and test the Python tools without any GPUs or executables.

```sh
suite=tests/regression/multigpu
python3 -B "$suite/run_tests.py" --list
python3 -B "$suite/test_tools.py"
```

The Python entry point defaults to a quick logical run. A full run uses the
partition counts listed for each case. With fewer physical devices it caps
the default physical counts at the visible count and removes duplicates.
P=1 runs the ordinary reference and checks selected logical paths.
Distributed physical checks require P=2 through 8. In `both` mode with
one selected device and no explicit counts, the physical suite is reported
as skipped. Explicit requests for unavailable physical GPUs fail.

```sh
CUDA_VISIBLE_DEVICES=0 python3 -B "$suite/run_tests.py" --mode quick
CUDA_VISIBLE_DEVICES=0 python3 -B "$suite/run_tests.py" --mode full
CUDA_VISIBLE_DEVICES=0,1 python3 -B "$suite/run_tests.py" --mode full --execution physical
CUDA_VISIBLE_DEVICES=3,1,2 python3 -B "$suite/run_tests.py" --mode full --execution both
```

Select individual cases or groups with comma-separated names. Filters replace
the quick subset. Required control runs are selected automatically.
An explicit partition list overrides the default counts within each case's
supported range. For example, some exchanges require exactly two partitions.

```sh
python3 -B "$suite/run_tests.py" --group geometry --partitions 2,3,8
python3 -B "$suite/run_tests.py" --case migration_nvt,geometry_exchange --partitions 4 --keep
python3 -B "$suite/run_tests.py" --features long --case nve_1000
```

Add optional checks with `--features long,netcdf,plumed`. Select only the
features available in the builds. NetCDF requires `-DUSE_NETCDF` and `ncdump`.
PLUMED requires `-DUSE_PLUMED` and a configured PLUMED installation.
The long check runs 1000 NVE steps with a silicon potential.

## Coverage

| Group | Checks |
|---|---|
| `partition` | Automatic and explicit x, y and z directions, shuffled atom order, selected groups, P=1 through 8 |
| `nep89` | Original solid, alloy and liquid inputs, skewed and partially periodic boxes, empty partitions, migration, multiple runs, append, restart and NVE drift |
| `geometry` | Periodic axis selection, rejection of open axes, eight-cell limit, box resize, migration, atoms outside open faces, periodic images, empty partitions receiving atoms and indirect NEP forces |
| `potentials` | NEP variants, sums and averages, D3, LJ, EAM, ADP, MEAM, SW, Tersoff and ILP |
| `auxiliary` | Active learning, observers, dipoles, polarizability, extrapolation and auxiliary cutoffs |
| `integrators` | Thermostats and barostats, walls, shocks, heat baths, moving groups, minimization, time steps, QTB and TTM |
| `ti` | Thermodynamic integration, spring constants, switching, multiple models and analytic dimer checks |
| `measurements` | Transport, structure, profiles, external actions, enhanced sampling, coarse graining and modal projections |
| `dispatch` | Single-device fallback reasons and outputs including fully nonperiodic boxes, consistent axes and independent replica allocation |
| `errors` | Invalid commands and partition counts, conflicting axes and radial/angular neighbor overflow |

MEAM, ILP, liquid TI, GKMA, HNEMA and native enhanced sampling check GPU 0 fallback.
Molecular cases check GPU 0 fallback for short-range, Ewald and PPPM inputs.
The spin ZBL case sets the outer radius equal to the radial cutoff, beyond the angular cutoff.
RDF, angular RDF, ADF, SRO, CNA and orientational order select GPU 0 for the entire input.
DOS, SDC, MSD, ionic conductivity, SHC, HAC, viscosity, HNEMD and HNEMDEC
also select GPU 0, as do coarse-grained output and reaction counting.
XRD retains partitioned coverage.

Positive comparisons use the same generated input and checks on each target.
The runner reuses the ordinary result within a case for identical input hashes.
When both targets run at the same P it also compares their outputs directly.
The replica case checks scheduling and the temperature ladder independently.
Failure cases require the expected diagnostic. Radial and angular overflow cases require a
partitioned run and an input error reporting a neighbor count above the model limit.

Checks include numerical finiteness, output shape, atom identity, thermo and
frame consistency, and comparisons against controls. The restart check uses
each target's own restart and compares the final state with a continuous run.
The NVE tests check each path's drift and compare the first sampled total
energy per atom. Field tolerances are in `checks.py`. Cases can set additional
output tolerances. `--repeats` controls marked repeatability checks (default 2).

Each distributed physical run must report the requested partition count,
direction and every directed peer-access pair. The report records whether
access was enabled. Hardware and runtime determine which links are available.
A logical run cannot exercise inter-device copies. Peer capability alone
does not identify the path taken by every transfer.

## Results

Use `--work-dir` to choose a parent for isolated runs and `--report` for a JSON
file. By default the report is next to the temporary run directory. It records
the revision, executable and input hashes, selected devices, skipped checks,
timings, comparison metrics and failures. A failure returns a nonzero exit
status and preserves the run directory. Successful runs remove it unless
`--keep` is set. Use `--fail-fast` to stop at the first failed comparison.
The default per-process timeout is 900 seconds, adjustable with `--timeout`.

## Performance

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -B "$suite/run_tests.py" --mode performance --execution physical --partitions 2,4
```

Performance mode first checks a short silicon trajectory on each requested
target. Use `--mode all` for full correctness before benchmarking. Select
`--phase solid`, `--phase water` or both (default). The fixed systems are
1,105,920 Cu atoms at 0.5 fs and 1,102,248 water atoms at 0.25 fs.

Each sample uses a fresh process, 10 warmup steps and 100 measured NVE steps
with a final thermo sample. Three samples alternate execution order. The
runner checks the reported rate against atom count and elapsed time, then
reports the arithmetic mean, sample coefficient of variation and ratio to
the single-device mean. Only physical runs report parallel efficiency.
There is no speedup threshold.
