.. _kw_compute_cmass:
.. index::
   single: compute_cmass (keyword in run.in)

``compute_cmass``
=====================

Track the center of mass of the system or one group in classical MD.

Syntax
------

::

  compute_cmass <sample_interval> [group <group_method> <group>]

Parameters
----------

* ``sample_interval`` is a positive integer giving the number of MD steps between samples.
* ``group <group_method> <group>`` selects one group by its zero-based grouping method and group ID.
  Omit ``group`` to include all atoms.

.. _cmass_out:

Output
------

.. index::
   single: cmass.out (output file)

Each run appends two ``#`` header lines and one row per sample to ``cmass.out``.
The four columns give simulation time in ps and the unwrapped center-of-mass coordinates :math:`x,y,z` in Å.
Sampling starts after ``sample_interval`` steps in each run. Time continues across successive runs in the same execution.

Examples
--------

To sample group 0 of grouping method 0 every 10 MD steps, use::

  compute_cmass 10 group 0 0

Notes
-----

The center of mass :math:`\sum_i m_i \mathbf r_i/\sum_i m_i` uses unwrapped Cartesian positions and may lie outside the box.
For a molecule or cluster, start with contiguous coordinates across periodic boundaries.

Periodic image tracking persists across consecutive classical runs once enabled.
A new process using :ref:`restart.xyz <restart_xyz>` starts tracking from the saved coordinates.
For matching trajectories, use :ref:`dump_xyz <kw_dump_xyz>` with ``unwrapped_position_only``.
