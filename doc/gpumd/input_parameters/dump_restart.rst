.. _kw_dump_restart:
.. index::
   single: dump_restart (keyword in run.in)

``dump_restart``
====================

Write the current configuration, including atomic velocities, to :ref:`restart.xyz <restart_xyz>` for continuing a simulation.

Syntax
------

::

  dump_restart <interval>

Parameters
----------

``interval`` is a positive integer giving the number of MD steps between updates.

Output
------

Each update overwrites :ref:`restart.xyz <restart_xyz>`.
Choose an interval that divides the run length to save the final step.

Examples
--------

Update the file every 100,000 steps::

  dump_restart 100000

Notes
-----

For saved magnetic moments and spin velocities, see :ref:`Spin restart <spin_restart>`.
