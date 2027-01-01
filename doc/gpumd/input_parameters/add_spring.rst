.. _kw_add_spring:
.. index::
   single: add_spring (keyword in run.in)

``add_spring``
==================

Attach a group to moving or stationary anchors, or connect two groups by a spring.

Syntax
------

::

  add_spring ghost_com <method> <id> <vx> <vy> <vz> <spring> <dx> <dy> <dz> [continue <spring_id>]
  add_spring ghost_atom <method> <id> <vx> <vy> <vz> <spring> <dx> <dy> <dz> [continue <spring_id>]
  add_spring com_com <method> <id_1> <id_2> <spring>

Replace ``spring`` on the same line with one of::

  couple <k> <R0>
  decouple <kx> <ky> <kz>

Parameters
----------

Select :ref:`groups <grouping_methods>` from ``model.xyz``. Forces on a center of mass (COM) are distributed among the atoms in proportion to their masses.

* ``ghost_com`` connects the group COM to one anchor.
* ``ghost_atom`` gives each atom its own anchor. Each input stiffness is divided by the number of atoms in the group.
* ``com_com`` connects the COMs of two distinct groups in the same grouping method and applies equal and opposite forces.

Each anchor starts at the initial COM or atom position plus the offset ``dx dy dz`` in Å.
Its velocity ``vx vy vz`` is in Å **per step**. Set all three components to zero for a stationary anchor.

Specify stiffnesses in eV/Å².

* ``couple`` uses a positive stiffness :math:`k` and a nonnegative rest length :math:`R_0` in Å.
  At separation :math:`R` the energy is :math:`k(R-R_0)^2/2`.
* ``decouple`` uses three independent nonnegative stiffnesses with zero rest length.
  Set a stiffness to zero to leave that direction free.

.. _spring_output:

Output
------

Each spring writes ``spring_gm<method>_g<id>_s<spring_id>.out`` at step indices 0, 100, 200, ... within each run.
The first row samples the first MD step.
For ``com_com`` the filename and force refer to the first group.
The columns are::

  step mode Fx Fy Fz Ftotal energy

``mode`` is 0 for ``ghost_com``, 1 for ``ghost_atom`` or 2 for ``com_com``.
Forces and their resultant magnitude are in eV/Å. The spring energy is in eV.

Examples
--------

Pull the COM of group 2 along x at 0.00005 Å/step::

  add_spring ghost_com 0 2 0.00005 0 0 decouple 10 0 0 0 0 0

Attach each atom to an initially coincident, stationary anchor::

  add_spring ghost_atom 0 2 0 0 0 couple 10 0 0 0 0

Connect groups 1 and 2 along x only::

  add_spring com_com 0 1 2 decouple 10 0 0

Notes
-----

You can use multiple springs per run.
For each grouping method and group ID, new springs take the lowest unused nonnegative ID without an existing output or restart file.

.. _spring_restart:

Each ghost spring saves its anchors at the end of the run in a file with the same stem and the extension ``.restart``.

To resume the first example with spring ID 0 and stop moving the anchor, use::

  add_spring ghost_com 0 2 0 0 0 decouple 10 0 0 0 0 0 continue 0

Keep the ghost mode, grouping method, group ID, spring ID and group size unchanged.
Use each ID only once per group in a run. You can change velocity and stiffness.
``continue`` ignores the new offset, appends to the output and replaces the restart file after successful completion.
