.. _run_in:
.. index::
   single: gpumd input files; Simulation protocol
   single: run.in

Simulation protocol (``run.in``)
********************************

Write one command per line in ``run.in``. GPUMD ignores blank lines and comments starting with ``#``.
Leave a space before an inline comment, as in ``run 1000 # equilibration``.

.. _multiple_runs:

Two-stage example
=================

Equilibrate at 300 K for 10 ps, then run for 100 ps at constant energy::

  potential nep.txt
  velocity 300
  time_step 1

  # Equilibration
  ensemble nvt_bdp 300 300 100
  dump_thermo 100
  run 10000

  # Production
  ensemble nve
  dump_thermo 100
  dump_xyz 1000 trajectory.xyz
  dump_restart 10000
  run 100000

Repeat ``dump_thermo`` to write :ref:`thermo.out <thermo_out>` in both stages.
The production run also writes :ref:`trajectory.xyz <dump_xyz>` and :ref:`restart.xyz <restart_xyz>`.

.. _run_in_command_order:

Command order
=============

After initialization, GPUMD executes commands in file order.
See the :ref:`keyword reference <gpumd_input_parameters>` for syntax and parameters.

* If used, :ref:`replicate <kw_replicate>` must be the first command.
* Place all :ref:`potential <kw_potential>` commands before the first calculation.
  To combine NEP models, follow the last ``potential`` with :ref:`potential_mode <kw_potential_mode>`.
* Use :ref:`velocity <kw_velocity>` at most once, before any ``change_box``, ``velocity_ramp``, ``correct_velocity``, ``minimize``, ``ensemble`` or ``run``.
  Velocities in :ref:`model.xyz <model_xyz>` take precedence.
* Specify exactly one :ref:`ensemble <kw_ensemble>` for each :ref:`run <kw_run>`.

Use a single ``run`` with :ref:`deposit <kw_deposit>` or :ref:`mc gcmc <kw_mc>`.
For :ref:`multi_replica <kw_multi_replica>`, end the file with a single ``run`` as in the :ref:`replica example <replica_run_in>`.

.. _run_in_command_scope:

When commands take effect
=========================

* :ref:`change_box <kw_change_box>` and :ref:`velocity_ramp <kw_velocity_ramp>` modify the current state **immediately**.
  :ref:`minimize <kw_minimize>` and static calculations such as :ref:`compute_elastic <kw_compute_elastic>` and :ref:`compute_phonon <kw_compute_phonon>` execute without a ``run`` command.
* Positions, velocities, the simulation cell and the last time step **carry over to the next run**.
  Potential settings also carry over, including :ref:`dftd3 <kw_dftd3>` and :ref:`kspace <kw_kspace>`.
* **Before each run**, repeat the commands needed for constraints (such as :ref:`fix <kw_fix>`), :ref:`Monte Carlo trials <kw_mc>`, measurements and output.
  For adaptive time stepping, repeat the displacement limit in :ref:`time_step <kw_time_step>`.

To continue in a new simulation, see :ref:`restart.xyz <restart_xyz>`.
