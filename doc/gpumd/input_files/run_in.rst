.. _run_in:
.. index::
   single: gpumd input files; Simulation protocol
   single: run.in

Simulation protocol (``run.in``)
********************************

Write one command per line in ``run.in``. GPUMD ignores blank lines and comments starting with ``#``.
Leave a space before an inline comment, as in ``run 1000 # equilibration``.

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

* If used, :ref:`replicate <kw_replicate>` must be the first command.
* Place all :ref:`potential <kw_potential>` commands before the first ``minimize`` or ``run``.
  To combine NEP models, put :ref:`potential_mode <kw_potential_mode>` after the last potential and before the first calculation.
* Use :ref:`velocity <kw_velocity>` at most once, before any ``change_box``, ``velocity_ramp``, ``correct_velocity``, ``minimize``, ``ensemble`` or ``run``.
  Velocities in :ref:`model.xyz <model_xyz>` take precedence.
* Specify exactly one :ref:`ensemble <kw_ensemble>` for each :ref:`run <kw_run>`.

Use exactly one ``run`` with :ref:`deposit <kw_deposit>` or :ref:`mc gcmc <kw_mc>`.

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

In ordinary MD, repeat the controls, measurements and output commands before each run that needs them.
This includes constraints such as :ref:`fix <kw_fix>` and Monte Carlo trials with ``mc canonical``, ``mc sgc`` or ``mc vcsgc``.
