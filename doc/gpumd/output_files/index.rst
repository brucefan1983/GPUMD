.. index::
   single: gpumd output files

Output files
============

**Append** adds data to an existing file. **Overwrite** replaces its contents.

.. rubric:: Trajectories and restart

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`thermo.out <thermo_out>`
     - :ref:`dump_thermo <kw_dump_thermo>`
     - Thermodynamic quantities
     - Append
   * - :ref:`dump.xyz <dump_xyz>`
     - :ref:`dump_xyz <kw_dump_xyz>`
     - Extended XYZ trajectory
     - :ref:`See options <dump_xyz_writing>`
   * - :ref:`restart.xyz <restart_xyz>`
     - :ref:`dump_restart <kw_dump_restart>`
     - Restart configuration
     - Overwrite
   * - :ref:`NetCDF trajectory <netcdf_trajectory>`
     - :ref:`dump_netcdf <kw_dump_netcdf>`
     - Per-atom trajectory data
     - Append
   * - :ref:`beads_dump_*.xyz <beads_output>`
     - :ref:`dump_beads <kw_dump_beads>`
     - One trajectory per bead
     - Append

.. rubric:: Static calculations and structural analysis

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`cohesive.out <cohesive_out>`
     - :ref:`compute_cohesive <kw_compute_cohesive>`
     - Cohesive energy curve
     - Overwrite
   * - :ref:`elastic.out <elastic_out>`
     - :ref:`compute_elastic <kw_compute_elastic>`
     - Elastic constants
     - Overwrite
   * - :ref:`hessian.out <hessian_out>`
     - :ref:`compute_hessian <kw_compute_hessian>`
     - Cartesian Hessian (default filename)
     - Overwrite
   * - :ref:`eigenvector.out <phonon_output>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Gamma-point modes
     - Overwrite
   * - :ref:`D.out <D_out>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Dynamical matrices
     - Overwrite
   * - :ref:`omega2.out <omega2_out>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Squared angular frequencies
     - Overwrite
   * - :ref:`rdf.out <rdf_out>`
     - :ref:`compute_rdf <kw_compute_rdf>`
     - Radial distribution function (:term:`RDF`)
     - Append
   * - :ref:`angular_rdf.out <angular_rdf_out>`
     - :ref:`compute_angular_rdf <kw_compute_angular_rdf>`
     - Angular-dependent radial distribution function (:term:`ARDF`)
     - Append
   * - :ref:`adf.out <adf_out>`
     - :ref:`compute_adf <kw_compute_adf>`
     - Angular distribution function (:term:`ADF`)
     - Append
   * - :ref:`xrd.out <xrd_out>`
     - :ref:`compute_xrd <kw_compute_xrd>`
     - X-ray diffraction intensities
     - Append
   * - :ref:`orientorder.out <orientorder_out>`
     - :ref:`compute_orientorder <kw_compute_orientorder>`
     - Bond-orientational order
     - Append
   * - :ref:`sro.out <sro_out>`
     - :ref:`compute_sro <kw_compute_sro>`
     - Warren-Cowley short-range order
     - Append
   * - :ref:`cna.out <cna_out>`
     - :ref:`compute_cna <kw_compute_cna>`
     - Crystal structure counts
     - Append
   * - :ref:`cluster.out <cluster_out>`
     - :ref:`compute_cluster <kw_compute_cluster>`
     - Cluster counts and sizes
     - Append
   * - :ref:`Reaction statistics <react_count_out>`
     - :ref:`compute_react_count <kw_compute_react_count>`
     - Species, bonds, coordination and optional events
     - Append

.. rubric:: Sampling and statistics

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`compute.out <compute_out>`
     - :ref:`compute <kw_compute>`
     - Time averages of group totals and temperatures
     - Append
   * - :ref:`compute_chunk.out <compute_chunk_out>`
     - :ref:`compute_chunk <kw_compute_chunk>`
     - Time averages in spatial bins
     - Append
   * - :ref:`cmass.out <cmass_out>`
     - :ref:`compute_cmass <kw_compute_cmass>`
     - Center of mass
     - Append
   * - :ref:`mcmd.out <mcmd_out>`
     - :ref:`mc <kw_mc>`
     - MC acceptance and composition
     - Append
   * - :ref:`model.xyz <gcmc_files>`
     - :ref:`mc gcmc <kw_mc>`
     - Configuration after each MC block
     - Overwrite

.. rubric:: Transport and time correlations

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`sdc.out <sdc_out>`
     - :ref:`compute_sdc <kw_compute_sdc>`
     - Velocity autocorrelation and self-diffusion coefficient
     - Append
   * - :ref:`msd.out <msd_out>`, :ref:`msd_step*.out <msd_out>`
     - :ref:`compute_msd <kw_compute_msd>`
     - Mean-square displacement and self-diffusion coefficient
     - Append
   * - :ref:`ic.out <ic_out>`
     - :ref:`compute_ic <kw_compute_ic>`
     - Ionic conductivity
     - Append
   * - :ref:`dos.out <dos_out>`, :ref:`mvac.out <mvac_out>`
     - :ref:`compute_dos <kw_compute_dos>`
     - Phonon density of states and velocity autocorrelation
     - Append
   * - :ref:`hac.out <hac_out>`
     - :ref:`compute_hac <kw_compute_hac>`
     - Heat current autocorrelation and running thermal conductivity
     - Append
   * - :ref:`kappa.out <kappa_out>`
     - :ref:`compute_hnemd <kw_compute_hnemd>`
     - Thermal conductivity
     - Append
   * - :ref:`onsager.out <onsager_out>`
     - :ref:`compute_hnemdec <kw_compute_hnemdec>`
     - Onsager coefficients
     - Append
   * - :ref:`shc.out <shc_out>`
     - :ref:`compute_shc <kw_compute_shc>`
     - Spectral heat current
     - Append
   * - :ref:`heatmode.out <heatmode_out>`
     - :ref:`compute_gkma <kw_compute_gkma>`
     - Modal heat currents
     - Append
   * - :ref:`kappamode.out <kappamode_out>`
     - :ref:`compute_hnema <kw_compute_hnema>`
     - Modal thermal conductivities
     - Append
   * - :ref:`viscosity.out <viscosity_out>`
     - :ref:`compute_viscosity <kw_compute_viscosity>`
     - Viscosity and stress autocorrelation function
     - Append
   * - :ref:`lsqt_dos.out <lsqt_dos_out>`
     - :ref:`compute_lsqt <kw_compute_lsqt>`
     - Electronic density of states
     - Append
   * - :ref:`lsqt_velocity.out <lsqt_velocity_out>`
     - :ref:`compute_lsqt <kw_compute_lsqt>`
     - Electron group velocity
     - Append
   * - :ref:`lsqt_sigma.out <lsqt_sigma_out>`
     - :ref:`compute_lsqt <kw_compute_lsqt>`
     - Electrical conductivity
     - Append
   * - :ref:`dpdt.out <dpdt_out>`
     - :ref:`compute_dpdt <kw_compute_dpdt>`
     - Total dipole-moment derivative and its time integral
     - Append

.. rubric:: Model evaluation and active learning

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`dipole.out <gpumd_dipole_out>`
     - :ref:`dump_dipole <kw_dump_dipole>`
     - Predicted dipole
     - Append
   * - :ref:`polarizability.out <gpumd_polarizability_out>`
     - :ref:`dump_polarizability <kw_dump_polarizability>`
     - Predicted polarizability
     - Append
   * - :ref:`observer.xyz <observer_xyz>`
     - :ref:`dump_observer <kw_dump_observer>`
     - Atomic data for each model
     - Append
   * - :ref:`observer.out <observer_out>`
     - :ref:`dump_observer <kw_dump_observer>`
     - Thermodynamic data per model
     - Append
   * - :ref:`active.xyz <active_xyz>`
     - :ref:`active <kw_active>`
     - Selected structures
     - Append
   * - :ref:`active.out <active_out>`
     - :ref:`active <kw_active>`
     - Time and force uncertainty
     - Append
   * - :ref:`extrapolation_dump.xyz <extrapolation_dump_xyz>`
     - :ref:`compute_extrapolation <kw_compute_extrapolation>`
     - Structures selected by extrapolation grade
     - Append

.. rubric:: Thermodynamic integration

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`ti.csv <ti_output>`
     - :ref:`ensemble ti <kw_ensemble_ti>`
     - Fixed coupling
     - Overwrite
   * - :ref:`ti_spring.csv <ti_spring_output>`, :ref:`ti_spring.yaml <ti_spring_output>`
     - :ref:`ensemble ti_spring <kw_ensemble_ti_spring>`
     - Harmonic reference
     - Overwrite
   * - :ref:`ti_liquid.csv <ti_liquid_output>`, :ref:`ti_liquid.yaml <ti_liquid_output>`
     - :ref:`ensemble ti_liquid <kw_ensemble_ti_liquid>`
     - Liquid reference
     - Overwrite
   * - :ref:`ti_nep.csv <ti_nep_output>`, :ref:`ti_nep.yaml <ti_nep_output>`
     - :ref:`ensemble ti_nep <kw_ensemble_ti_nep>`
     - NEP switching
     - Overwrite
   * - :ref:`ti_as.csv <ti_as_output>`
     - :ref:`ensemble ti_as <kw_ensemble_ti_as>`
     - Adiabatic switching
     - Overwrite
   * - :ref:`ti_rs.csv <ti_rs_output>`
     - :ref:`ensemble ti_rs <kw_ensemble_ti_rs>`
     - Reversible scaling
     - Overwrite

.. rubric:: External forces, deposition, shock waves and TTM

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - Mode
   * - :ref:`spring_gm*_g*_s*.out <spring_output>`
     - :ref:`add_spring <kw_add_spring>`
     - Spring force and energy data
     - New or append
   * - :ref:`spring_gm*_g*_s*.restart <spring_restart>`
     - :ref:`add_spring <kw_add_spring>`
     - Ghost-spring restart state
     - Overwrite
   * - :ref:`User-defined file <indenter_output>`
     - :ref:`add_indenter <kw_add_indenter>`
     - Indenter position, reaction force, and interaction energy
     - Append
   * - :ref:`deposited_N.xyz <deposit_output>`
     - :ref:`deposit <kw_deposit>`
     - Structure after each deposition sub-run
     - New file per block
   * - :ref:`*_hist.txt <shock_nemd_hist_out>`
     - :ref:`dump_shock_nemd <kw_dump_shock_nemd>`
     - Shock profiles along x
     - Overwrite
   * - :ref:`ttm_electron_temperature.out <ttm_electron_temperature_out>`
     - :ref:`ensemble ttm or heat_ttm <kw_ensemble_ttm>`
     - Electron temperatures on the grid
     - Overwrite

.. _replica_output_files:

.. rubric:: Replica dynamics

Fresh runs overwrite existing files.
The last column shows how each file is written on resume.

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 32 31 22 15

   * - :ref:`NVT REMD <replica_remd_nvt_output>`
     - :ref:`NPT REMD <replica_remd_npt_output>`
     - Contents
     - On resume
   * - :ref:`remd_temps.in <replica_remd_temps>`
     - :ref:`remd_npt_conditions.out <replica_remd_npt_conditions>`
     - Target conditions
     - Overwrite
   * - :ref:`remd_exchange.out <replica_remd_exchange>`
     - :ref:`remd_npt_exchange.out <replica_remd_npt_exchange>`
     - Exchange attempts
     - Append
   * - :ref:`remd_temperature_status.out <replica_remd_status>`
     - :ref:`remd_npt_status.out <replica_remd_npt_status>`
     - Replica assignments
     - Append
   * - :ref:`remd_thermo.out <replica_remd_thermo>`
     - :ref:`remd_npt_thermo.out <replica_remd_npt_thermo>`
     - Thermodynamic data
     - Append
   * - :ref:`remd_ladder.out <replica_remd_ladder>`
     - :ref:`remd_npt_pairs.out <replica_remd_npt_pairs>`
     - Pair statistics
     - Overwrite

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 31 25 30 14

   * - File
     - Command
     - Contents
     - On resume
   * - :ref:`prd_events.out <replica_prd_events>`
     - :ref:`multi_replica prd <replica_prd>`
     - Transitions and physical clock
     - Append
   * - :ref:`Replica trajectory files <replica_trajectory>`
     - :ref:`dump_xyz <replica_kw_dump_xyz>`
     - Atomic configurations
     - Append
   * - :ref:`Replica restart files <replica_restart>`
     - :ref:`multi_replica <kw_multi_replica>`
     - State for continuing a run
     - Overwrite

.. toctree::
   :hidden:
   :maxdepth: 1

   thermo_out
   dump_xyz
   restart_xyz
   D_out
   xrd_out
   compute_out
   mcmd_out
   dos_out
   hac_out
   kappa_out
   onsager_out
   shc_out
   heatmode_out
   kappamode_out
   viscosity_out
   dpdt_out
   remd_nvt
   remd_npt
   prd_events
   replica_trajectory
   replica_restart
