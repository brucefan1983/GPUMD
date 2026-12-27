.. _run_in:
.. index::
   single: gpumd input files; Simulation protocol
   single: run.in

Simulation protocol (``run.in``)
********************************

Write one command per line in ``run.in``. GPUMD ignores blank lines and text after ``#``.

File format
===========

::

   keyword parameter_1 parameter_2 ...

.. _run_in_command_order:

Command order
=============

For ordinary MD, load the potential, initialize velocities if needed, optionally minimize the energy, then set the ensemble, time step and outputs before running.
See the :ref:`two-stage example <multiple_runs>` for equilibration followed by production.
To continue in a new simulation, see :ref:`restart.xyz <restart_xyz>`.

The following rules apply:

* If used, :ref:`replicate <kw_replicate>` must be the first command.
* Place all :ref:`potential <kw_potential>` commands before the first ``minimize`` or ``run``.
  To combine NEP models, put :ref:`potential_mode <kw_potential_mode>` after the last potential and before the first calculation.
* Use :ref:`velocity <kw_velocity>` at most once, before any ``change_box``, ``velocity_ramp``, ``correct_velocity``, ``add_random_force``, ``minimize``, ``ensemble`` or ``run``.
  Velocities in :ref:`model.xyz <model_xyz>` take precedence.
* Specify exactly one :ref:`ensemble <kw_ensemble>` for each :ref:`run <kw_run>`.

Replica dynamics use :ref:`multi_replica <kw_multi_replica>`, a :ref:`restricted command set <replica_input_parameters>` and a single final ``run``.
See the :ref:`replica input example <replica_run_in>`.

Keyword overview
================

In ordinary MD, GPUMD initializes the system, then executes the remaining commands in file order.
See the :ref:`keyword reference <gpumd_input_parameters>` for syntax and parameters.

Simulation setup
^^^^^^^^^^^^^^^^

* The potential settings, including :ref:`dftd3 <kw_dftd3>` and :ref:`kspace <kw_kspace>`, apply across runs.
* :ref:`change_box <kw_change_box>` and :ref:`velocity_ramp <kw_velocity_ramp>` change the current state immediately.
* The last value of :ref:`time_step <kw_time_step>` carries over to the next run. Repeat the optional displacement limit for each run that needs it.

Static calculations
^^^^^^^^^^^^^^^^^^^

These commands execute immediately, without a ``run`` command:

:ref:`minimize <kw_minimize>`, :ref:`minimize spin_fire <spin_fire_minimize>`, :ref:`compute_cohesive <kw_compute_cohesive>`, :ref:`compute_elastic <kw_compute_elastic>`, :ref:`compute_hessian <kw_compute_hessian>`, :ref:`compute_phonon <kw_compute_phonon>`.

Settings for the next run
^^^^^^^^^^^^^^^^^^^^^^^^^

Repeat the following commands before each run that needs them.

* **Control** — :ref:`add_efield <kw_add_efield>`, :ref:`add_force <kw_add_force>`, :ref:`add_indenter <kw_add_indenter>`, :ref:`add_mfield <kw_add_mfield>`, :ref:`add_spring <kw_add_spring>`, :ref:`correct_velocity <kw_correct_velocity>`, :ref:`deform <kw_deform>`, :ref:`deposit <kw_deposit>`, :ref:`electron_stop <kw_electron_stop>`, :ref:`fix <kw_fix>`, :ref:`mc <kw_mc>`, :ref:`move <kw_move>`, :ref:`plumed <kw_plumed>`.
* **Structure and local properties** — :ref:`compute <kw_compute>`, :ref:`compute_adf <kw_compute_adf>`, :ref:`compute_angular_rdf <kw_compute_angular_rdf>`, :ref:`compute_chunk <kw_compute_chunk>`, :ref:`compute_cluster <kw_compute_cluster>`, :ref:`compute_cmass <kw_compute_cmass>`, :ref:`compute_cna <kw_compute_cna>`, :ref:`compute_orientorder <kw_compute_orientorder>`, :ref:`compute_rdf <kw_compute_rdf>`, :ref:`compute_react_count <kw_compute_react_count>`, :ref:`compute_sro <kw_compute_sro>`, :ref:`compute_xrd <kw_compute_xrd>`.
* **Transport and correlations** — :ref:`compute_dos <kw_compute_dos>`, :ref:`compute_dpdt <kw_compute_dpdt>`, :ref:`compute_gkma <kw_compute_gkma>`, :ref:`compute_hac <kw_compute_hac>`, :ref:`compute_hnema <kw_compute_hnema>`, :ref:`compute_hnemd <kw_compute_hnemd>`, :ref:`compute_hnemdec <kw_compute_hnemdec>`, :ref:`compute_ic <kw_compute_ic>`, :ref:`compute_lsqt <kw_compute_lsqt>`, :ref:`compute_msd <kw_compute_msd>`, :ref:`compute_sdc <kw_compute_sdc>`, :ref:`compute_shc <kw_compute_shc>`, :ref:`compute_viscosity <kw_compute_viscosity>`.
* **Output** — :ref:`active <kw_active>`, :ref:`compute_extrapolation <kw_compute_extrapolation>`, :ref:`dump_beads <kw_dump_beads>`, :ref:`dump_dipole <kw_dump_dipole>`, :ref:`dump_netcdf <kw_dump_netcdf>`, :ref:`dump_observer <kw_dump_observer>`, :ref:`dump_polarizability <kw_dump_polarizability>`, :ref:`dump_restart <kw_dump_restart>`, :ref:`dump_shock_nemd <kw_dump_shock_nemd>`, :ref:`dump_thermo <kw_dump_thermo>`, :ref:`dump_xyz <kw_dump_xyz>`.
