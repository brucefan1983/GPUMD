.. _kw_velocity_ramp:
.. index::
   single: velocity_ramp (keyword in run.in)

``velocity_ramp``
=================

Add a position-dependent linear velocity profile to the current atomic velocities once.
The existing velocities are preserved and the specified increment is added.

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

Examples
--------

Add a shear-like initial velocity field to all atoms:

::

  velocity_ramp vx -0.001 0.001 y 10 90

For boundary-driven tensile loading, use grouping method 0 with group 0 fixed,
group 1 moving, and group 2 containing the free atoms:

::

  fix 0
  move 1 0.0001 0 0
  velocity_ramp vx 0 0.0001 x 7.5 192.5 group 0 2
  ensemble nvt_bdp 1 1 100
  run 100000

Output
------

None.

Notes
-----

The command executes immediately when read, including between successive runs.
Each occurrence adds the velocity profile once.
