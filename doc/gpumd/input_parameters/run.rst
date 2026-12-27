.. _kw_run:
.. index::
   single: run (keyword in run.in)

``run``
===========

Run a number of :term:`MD` steps according to the settings specified for the current run.

With :ref:`multi_replica <kw_multi_replica>`, specify one ``run`` command at the end of ``run.in``.
See :ref:`replica_kw_run` for how steps are counted in REMD, PRD, and resumed runs.

Syntax
------

::

  run <number_of_steps>

Parameters
----------

``number_of_steps`` is a positive integer giving the number of MD steps.

Output
------

Output is controlled by the measurement and dump commands enabled for this run; see :doc:`../output_files/index`.

Examples
--------

Run one million steps::

  run 1000000

Notes
-----

.. _multiple_runs:

Multiple runs
^^^^^^^^^^^^^

Each run continues from the current positions, velocities and cell.
See :ref:`run.in <run_in_command_order>` for the settings to repeat.

Sampling intervals start over at each run.
Averages and correlation functions are accumulated separately even when results are appended to the same file.

Equilibrate at 300 K, then run NVE production::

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

The production run starts with the equilibrated velocities.
Repeat ``dump_thermo`` for both runs. Here, trajectory and restart files are written only during production.
