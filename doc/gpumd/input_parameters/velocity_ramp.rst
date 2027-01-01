.. _kw_velocity_ramp:
.. index::
   single: velocity_ramp (keyword in run.in)

``velocity_ramp``
=================

Add a position-dependent linear velocity profile to the current atomic velocities once.

Syntax
------

::

  velocity_ramp <vdim> <vlo> <vhi> <dim> <clo> <chi> [group <grouping_method> <group_label>]

Parameters
----------

* ``vdim`` is the velocity component: ``vx``, ``vy``, or ``vz``.
* ``vlo`` and ``vhi`` are the endpoint velocity increments in Å/fs.
* ``dim`` is the Cartesian position component: ``x``, ``y``, or ``z``.
* ``clo`` and ``chi`` are the lower and upper Cartesian coordinates in Å, with ``chi > clo``.
* ``group`` restricts the profile to one :ref:`group <grouping_methods>` (default all atoms).

The velocity increment varies linearly from ``vlo`` at ``clo`` to ``vhi`` at ``chi``.
Outside this interval, GPUMD uses the nearer endpoint value.

Output
------

None.

Examples
--------

Add a shear velocity profile to all atoms::

  velocity_ramp vx -0.001 0.001 y 10 90

For tensile loading, fix group 0, move group 1 and add a ramp to group 2::

  fix 0
  move 1 0.0001 0 0
  velocity_ramp vx 0 0.0001 x 7.5 192.5 group 0 2
  ensemble nvt_bdp 1 1 100
  run 100000

Notes
-----

This command executes immediately, including between successive runs.
