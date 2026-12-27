.. index::
   single: gpumd output files

Output files
============

Output files are created by the commands listed below.
**Append** keeps existing data and adds new results; **Overwrite** replaces existing contents.
A file page describes its columns, units, and any headers or blocks needed to separate runs.

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: auto

   * - File name
     - Generating keyword
     - Brief description
     - Output mode
   * - :ref:`thermo.out <thermo_out>`
     - :ref:`dump_thermo <kw_dump_thermo>`
     - Global thermodynamic quantities
     - Append
   * - :ref:`restart.xyz <restart_xyz>`
     - :ref:`dump_restart <kw_dump_restart>`
     - The restart file
     - Overwrite
   * - :ref:`dump.xyz <dump_xyz>`
     - :ref:`dump_xyz <kw_dump_xyz>`
     - Extended XYZ trajectory
     - :ref:`By filename and split option <dump_xyz_writing>`
   * - :ref:`NetCDF trajectory <netcdf_trajectory>`
     - :ref:`dump_netcdf <kw_dump_netcdf>`
     - Per-atom data in a user-named file
     - Append
   * - :ref:`observer.xyz <observer_xyz>`
     - :ref:`dump_observer <kw_dump_observer>`
     - Atomistic quantities for each NEP model
     - Append
   * - :ref:`observer.out <observer_out>`
     - :ref:`dump_observer <kw_dump_observer>`
     - Thermodynamic quantities for each NEP model
     - Append
   * - :ref:`active.xyz <active_xyz>`
     - :ref:`active <kw_active>`
     - Structures selected through active learning
     - Append
   * - :ref:`active.out <active_out>`
     - :ref:`active <kw_active>`
     - Simulation time and uncertainty during active learning
     - Append
   * - :ref:`dipole.out <gpumd_dipole_out>`
     - :ref:`dump_dipole <kw_dump_dipole>`
     - Predicted dipole
     - Append
   * - :ref:`polarizability.out <gpumd_polarizability_out>`
     - :ref:`dump_polarizability <kw_dump_polarizability>`
     - Predicted polarizability
     - Append
   * - ``beads_dump_<k>.xyz`` (:ref:`details <kw_dump_beads>`)
     - :ref:`dump_beads <kw_dump_beads>`
     - Per-bead trajectories for PIMD-related runs
     - Append
   * - :ref:`compute.out <compute_out>`
     - :ref:`compute <kw_compute>`
     - Time and space (group) averaged quantities
     - Append
   * - :ref:`compute_chunk.out <compute_chunk_out>`
     - :ref:`compute_chunk <kw_compute_chunk>`
     - Time-averaged quantities in dynamic spatial bins
     - Append
   * - :ref:`Reaction statistics <react_count_out>`
     - :ref:`compute_react_count <kw_compute_react_count>`
     - Species, bonds, coordination and optional events
     - Append
   * - :ref:`cmass.out <cmass_out>`
     - :ref:`compute_cmass <kw_compute_cmass>`
     - Center of mass
     - Append
   * - :ref:`hessian.out <hessian_out>`
     - :ref:`compute_hessian <kw_compute_hessian>`
     - Analytic Cartesian Hessian
     - Overwrite
   * - :ref:`elastic.out <elastic_out>`
     - :ref:`compute_elastic <kw_compute_elastic>`
     - Elastic constants
     - Overwrite
   * - :ref:`extrapolation_dump.xyz <extrapolation_dump_xyz>`
     - :ref:`compute_extrapolation <kw_compute_extrapolation>`
     - Structures selected by the NEP extrapolation grade
     - Append
   * - :ref:`ttm_electron_temperature.out <ttm_electron_temperature_out>`
     - :ref:`ensemble <kw_ensemble>` with ``ttm`` or ``heat_ttm``
     - Electron temperature snapshots on the TTM grid
     - Overwrite
   * - ``ti.csv``
     - :ref:`ensemble ti <kw_ensemble_ti>`
     - Fixed coupling
     - Overwrite
   * - ``ti_as.csv``
     - :ref:`ensemble ti_as <kw_ensemble_ti_as>`
     - Adiabatic switching
     - Overwrite
   * - ``ti_rs.csv``
     - :ref:`ensemble ti_rs <kw_ensemble_ti_rs>`
     - Reversible scaling
     - Overwrite
   * - ``ti_spring.csv``, ``ti_spring.yaml``
     - :ref:`ensemble ti_spring <kw_ensemble_ti_spring>`
     - Harmonic reference
     - Overwrite
   * - ``ti_liquid.csv``, ``ti_liquid.yaml``
     - :ref:`ensemble ti_liquid <kw_ensemble_ti_liquid>`
     - Liquid reference
     - Overwrite
   * - ``ti_nep.csv``, ``ti_nep.yaml``
     - :ref:`ensemble ti_nep <kw_ensemble_ti_nep>`
     - NEP switching
     - Overwrite
   * - :ref:`hac.out <hac_out>`
     - :ref:`compute_hac <kw_compute_hac>`
     - Thermal conductivity data from the :term:`EMD` method
     - Append
   * - :ref:`kappa.out <kappa_out>`
     - :ref:`compute_hnemd <kw_compute_hnemd>`
     - Thermal conductivity data from the :term:`HNEMD` method
     - Append
   * - :ref:`shc.out <shc_out>`
     - :ref:`compute_shc <kw_compute_shc>`
     - Spectral heat current (:term:`SHC`) data
     - Append
   * - :ref:`heatmode.out <heatmode_out>`
     - :ref:`compute_gkma <kw_compute_gkma>`
     - Modal heat current data from :term:`GKMA` method
     - Append
   * - :ref:`kappamode.out <kappamode_out>`
     - :ref:`compute_hnema <kw_compute_hnema>`
     - Modal thermal conductivity data from :term:`HNEMA` method
     - Append
   * - :ref:`dos.out <dos_out>`, :ref:`mvac.out <mvac_out>`
     - :ref:`compute_dos <kw_compute_dos>`
     - Phonon density of states (:term:`PDOS`) data
     - Append
   * - :ref:`dpdt.out <dpdt_out>`
     - :ref:`compute_dpdt <kw_compute_dpdt>`
     - Total dipole-moment derivative and its time integral
     - Append
   * - :ref:`sdc.out <sdc_out>`
     - :ref:`compute_sdc <kw_compute_sdc>`
     - Self-diffusion coefficient (:term:`SDC`) data
     - Append
   * - :ref:`msd.out <msd_out>`
     - :ref:`compute_msd <kw_compute_msd>`
     - Mean-square displacement (:term:`MSD`) data
     - Append
   * - :ref:`ic.out <ic_out>`
     - :ref:`compute_ic <kw_compute_ic>`
     - Ionic conductivity (:term:`IC`) data
     - Append
   * - :ref:`cohesive.out <cohesive_out>`
     - :ref:`compute_cohesive <kw_compute_cohesive>`
     - Cohesive energy curve
     - Overwrite
   * - :ref:`eigenvector.out <eigenvector_in>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Modes at the Gamma point
     - Overwrite
   * - :ref:`D.out <D_out>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Dynamical matrices :math:`D(\boldsymbol{k})` for the input k points
     - Overwrite
   * - :ref:`omega2.out <omega2_out>`
     - :ref:`compute_phonon <kw_compute_phonon>`
     - Phonon angular frequency squared :math:`\omega^2(\boldsymbol{k})` for the input :math:`\boldsymbol{k}`-points
     - Overwrite
   * - :ref:`viscosity.out <viscosity_out>`
     - :ref:`compute_viscosity <kw_compute_viscosity>`
     - Viscosity and stress autocorrelation function
     - Append
   * - :ref:`onsager.out <onsager_out>`
     - :ref:`compute_hnemdec <kw_compute_hnemdec>`
     - Onsager coefficients
     - Append
   * - :ref:`rdf.out <rdf_out>`
     - :ref:`compute_rdf <kw_compute_rdf>`
     - Radial distribution function (:term:`RDF`)
     - Append
   * - :ref:`xrd.out <xrd_out>`
     - :ref:`compute_xrd <kw_compute_xrd>`
     - X-ray diffraction intensities on a reciprocal-space grid
     - Append
   * - :ref:`adf.out <adf_out>`
     - :ref:`compute_adf <kw_compute_adf>`
     - Angular distribution function (:term:`ADF`)
     - Append
   * - :ref:`angular_rdf.out <angular_rdf_out>`
     - :ref:`compute_angular_rdf <kw_compute_angular_rdf>`
     - Angular-dependent radial distribution function (:term:`ARDF`)
     - Append
   * - :ref:`mcmd.out <mcmd_out>`
     - :ref:`mc <kw_mc>`
     - Acceptance ratio and species concentrations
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
   * - :ref:`orientorder.out <orientorder_out>`
     - :ref:`compute_orientorder <kw_compute_orientorder>`
     - Steinhardt bond-orientational order parameters
     - Append
   * - :ref:`sro.out <sro_out>`
     - :ref:`compute_sro <kw_compute_sro>`
     - Multi-shell Warren-Cowley short-range order parameters
     - Append
   * - :ref:`cna.out <cna_out>`
     - :ref:`compute_cna <kw_compute_cna>`
     - Crystal structure counts from Common Neighbor Analysis
     - Append
   * - :ref:`cluster.out <cluster_out>`
     - :ref:`compute_cluster <kw_compute_cluster>`
     - Geometric cluster counts, size moments, and histograms
     - Append
   * - :ref:`shock-wave histogram files <shock_nemd_hist_out>`
     - :ref:`dump_shock_nemd <kw_dump_shock_nemd>`
     - ``temperature_hist.txt``, stress, density, and particle-velocity profiles
     - Overwrite
   * - ``spring_gm*_g*_s*.out`` (:ref:`details <kw_add_spring>`)
     - :ref:`add_spring <kw_add_spring>`
     - Spring force and energy data
     - New file; append with ``continue``
   * - ``spring_gm*_g*_s*.restart`` (:ref:`details <kw_add_spring>`)
     - :ref:`add_spring <kw_add_spring>`
     - Ghost-spring restart state
     - Overwrite
   * - ``<filename>`` (user-specified)
     - :ref:`add_indenter <kw_add_indenter>`
     - Indenter position, reaction force, and interaction energy
     - Append
   * - ``deposited_N.xyz`` (:ref:`details <kw_deposit>`)
     - :ref:`deposit <kw_deposit>`
     - Structure after each deposition sub-run
     - One file per sub-run

.. toctree::
   :maxdepth: 1
   :caption: Contents

   cohesive_out
   compute_out
   ttm_electron_temperature_out
   D_out
   ic_out
   dos_out
   dpdt_out
   hac_out
   heatmode_out
   kappa_out
   kappamode_out
   mvac_out
   omega2_out
   restart_xyz
   spin_restart
   dump_xyz
   observer_xyz
   observer_out
   dipole_out
   polarizability_out
   active_xyz
   active_out
   sdc_out
   msd_out
   cmass_out
   shc_out
   thermo_out
   viscosity_out
   onsager_out
   rdf_out
   xrd_out
   adf_out
   mcmd_out
   lsqt_dos_out
   lsqt_velocity_out
   lsqt_sigma_out
   angular_rdf_out
   orientorder_out
   sro_out
   cna_out
   cluster_out

.. _replica_output_files:

Replica dynamics
----------------

Runs with :ref:`multi_replica <kw_multi_replica>` automatically write the diagnostics below.
Trajectories require :ref:`replica trajectory output <replica_kw_dump_xyz>`.
Fresh runs overwrite diagnostics and trajectories; resumed runs append.
Temperature ladders, ladder reports, and restart files are overwritten.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - File name
     - Generating keyword
     - Brief description
     - Output mode
   * - :ref:`remd_temps.in <replica_remd_temps>`
     - :ref:`multi_replica remd <replica_remd>`
     - Temperature ladder
     - Overwrite
   * - :ref:`remd_exchange.out <replica_remd_exchange>`
     - :ref:`multi_replica remd <replica_remd>`
     - Exchange attempts
     - Append on resume
   * - :ref:`remd_temperature_status.out <replica_remd_status>`
     - :ref:`multi_replica remd <replica_remd>`
     - Replica-to-temperature mapping
     - Append on resume
   * - :ref:`remd_thermo.out <replica_remd_thermo>`
     - :ref:`multi_replica remd <replica_remd>`
     - Target temperatures, energies, and volumes
     - Append on resume
   * - :ref:`remd_ladder.out <replica_remd_ladder>`
     - :ref:`multi_replica remd <replica_remd>`
     - Acceptance statistics
     - Overwrite
   * - :ref:`remd_npt_*.out <replica_remd_npt_output>`
     - :ref:`multi_replica remd <replica_remd_npt>`
     - Temperature-pressure conditions, exchanges, and thermodynamic states
     - Append on resume; conditions and pair reports overwrite
   * - :ref:`prd_events.out <replica_prd_events>`
     - :ref:`multi_replica prd <replica_prd>`
     - Transitions and physical clock
     - Append on resume
   * - :ref:`Replica trajectory files <replica_trajectory>`
     - :ref:`dump_xyz <replica_kw_dump_xyz>`
     - Atomic configurations
     - Append on resume
   * - :ref:`Replica restart files <replica_restart>`
     - :ref:`multi_replica <kw_multi_replica>`
     - State for continuing a run
     - Overwrite

.. toctree::
   :maxdepth: 1

   remd_temps
   remd_exchange
   remd_status
   remd_thermo
   remd_ladder
   remd_npt
   prd_events
   replica_trajectory
   replica_restart
