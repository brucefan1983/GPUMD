# Durable behavior-contract diagnostics

`full` is the differential acceptance suite. It runs all 157 manifest cases:

```text
Summary: 157 passed, 0 failed; relations: 0 passed, 0 failed, 0 skipped
```

The 22 focused suites are diagnostic views of the same manifest and do not
replace the `full` acceptance run. The correctness tests below are run separately
against the current executable.

## Diagnostic suites

| Suite | Behavior covered |
|---|---|
| `quick` | representative smoke subset |
| `standard` | conventional NVE, NVT, and NPT dynamics |
| `mttk` | MTTK thermostat/barostat and pressure coupling |
| `adaptive_time_step` | displacement-limited step adjustment |
| `heat` | heat baths, fixed-power transport, and TTM workflows |
| `pimd` | PIMD state, RPMD/TRPMD transitions, and bead output |
| `special` | MSST, NPHug, and moving-wall ensembles |
| `ti` | thermodynamic-integration variants |
| `lifecycle` | multiple runs and setting propagation/reset |
| `parser` | lexical and top-level command parsing |
| `parsing_validation` | accepted late settings and representative MSD options |
| `actions` | Action ordering, execution, output, and cleanup |
| `molecular` | four-site carbon chain, SPC/Fw water with PPPM, and a harmonic improper across a periodic boundary |
| `potential` | potential initialization, transition, and consumers |
| `snapshot` | supported commands that depend on later input settings |
| `state` | force/integrator state across runs |
| `first_step_init` | initialization consumed by the first integration step |
| `static` | non-dynamics calculations |
| `transport` | transport measurements |
| `pppm` | spacing input, mesh rounding, box changes, run reuse, and related qNEP cases |
| `training` | NEP-family training with TTT, FFF, and mixed boundary conditions |
| `prediction` | NEP prediction from a fixed model over multiple batches |

## Cross-case relation oracles

All 25 relations are checked in `tests_pytest/test_behavior_contracts.py`
against the current executable. Each original case is executed once and shared
by the relevant checks. The two PPPM default-equivalence relations retain the
original same-mesh numerical tolerances; all other relations remain byte-exact.
The representative numerical paths are retained for baseline/candidate comparison.

| Relation | Oracle |
|---|---|
| `neighbor_alias_translation_invariance` | translated two-atom periodic systems produce identical thermodynamics |
| `compute_chunk_output_concatenation` | multiple chunk Actions produce the ordered concatenation of standalone outputs |
| `compute_chunk_restart_equality` | standalone and combined chunk Actions leave the same restart state |
| `dos_output_equality` | DOS output is unchanged by adding SDC or reversing Action order |
| `mvac_output_equality` | MVAC output is unchanged by adding SDC or reversing Action order |
| `sdc_output_equality` | SDC output is unchanged by adding DOS or reversing Action order |
| `dos_sdc_thermo_equality` | DOS/SDC combinations leave thermodynamics unchanged |
| `dos_sdc_restart_equality` | DOS/SDC combinations leave restart state unchanged |
| `phonon_d_output_equality` | leading comments/blanks before `replicate` do not change the dynamical matrix |
| `phonon_omega2_output_equality` | leading comments/blanks before `replicate` do not change phonon frequencies |
| `hnemdec_onsager_placement_equality` | HNEMDEC placement before or after its ensemble gives identical Onsager output |
| `hnemdec_thermo_placement_equality` | HNEMDEC placement does not change thermodynamics |
| `hnemdec_restart_placement_equality` | HNEMDEC placement does not change restart state |
| `observer_first_run_output_equality` | implicit and explicit observer controls agree in the first run |
| `observer_first_run_xyz_equality` | implicit and explicit observer controls emit the same first-run trajectory |
| `observer_reset_second_run_equality` | average-observer state resets before the second run |
| `observer_reset_restart_equality` | observer reset leaves the expected restart state |
| `msd_option_order_equality` | supported MSD option orders produce identical output |
| `active_observer_independence_out` | enabling `dump_observer` does not change active-learning uncertainty output |
| `active_observer_independence_xyz` | enabling `dump_observer` does not change selected active structures |
| `dump_dipole_thermo_side_effect` | dipole response dumping leaves thermodynamics unchanged |
| `dump_dipole_xyz_side_effect` | dipole response dumping leaves the trajectory unchanged |
| `dump_polarizability_thermo_side_effect` | polarizability response dumping leaves thermodynamics unchanged |
| `pppm_default_equivalence_thermo` | four default input forms give equivalent thermodynamics |
| `pppm_default_equivalence_state` | four default input forms give equivalent coordinates, forces, energy and global virial |

The single-version input and measurement rejection tests complement these
relations. They preserve sequential validation of late or
duplicate `replicate`, malformed optional arguments, conflicting MSD selections,
and zero or negative output intervals. Cases that reject a command after a
completed run also verify that the earlier run finished before the later error
was reported. Duplicate `dftd3`/`kspace` and incompatible model checks also
live in pytest, as do invalid PPPM spacing and mesh-overflow checks.

To inspect a failure with a focused suite:

```bash
python3 tests_regression/run_regression.py \
  --repo-root /path/to/GPUMD \
  --baseline /path/to/gpumd_baseline \
  --candidate /path/to/gpumd_candidate \
  --suite parsing_validation \
  --keep-all
```

Differential acceptance uses `--suite full` with both the GPUMD and NEP
baseline/candidate executable pairs. Also run the migrated correctness tests:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m pytest -q tests_pytest/test_behavior_contracts.py
```
