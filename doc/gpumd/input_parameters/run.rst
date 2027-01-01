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

The measurement and dump commands for this run determine the :doc:`output files <../output_files/index>`.

Examples
--------

::

  run 10000

See the :ref:`two-stage example in run.in <multiple_runs>` for equilibration followed by production.

Notes
-----

Sampling intervals start over at each run.
Averages and correlation functions are accumulated separately even when results are appended to the same file.
See :ref:`run.in <run_in_command_scope>` for the settings to repeat between runs.
