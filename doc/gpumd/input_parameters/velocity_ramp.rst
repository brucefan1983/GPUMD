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
* ``vlo`` and ``vhi`` are the endpoint velocity increments in Å/fs. Both may be positive, zero, or negative.
* ``dim`` is the Cartesian position component: ``x``, ``y``, or ``z``.
* ``clo`` and ``chi`` are the lower and upper Cartesian coordinates in Å, with ``chi > clo``.
* The optional ``group`` restricts the operation to one group in the specified grouping method in ``model.xyz``.
  Without it, the operation applies to every atom. An empty selected group is a no-op.

For each selected atom, let :math:`r` be its current Cartesian coordinate in direction ``dim``.
The increment added to the selected velocity component is

.. math::

   s = \min\left(1, \max\left(0, \frac{r-c_{\mathrm{lo}}}{c_{\mathrm{hi}}-c_{\mathrm{lo}}}\right)\right),
   \qquad \Delta v = (1-s)v_{\mathrm{lo}}+s v_{\mathrm{hi}}.

Coordinates outside the interval use the corresponding endpoint increment.
Other velocity components, unselected atoms, and all positions are unchanged.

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
