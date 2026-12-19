.. _kw_add_force:
.. index::
   single: add_force (keyword in run.in)

``add_force``
=================

Add an external force to each atom in one or more groups during a run.

Syntax
------

::

  add_force <group_method> <group_id> <Fx> <Fy> <Fz>
  add_force <group_method> <group_id> <add_force_file>
  add_force <group_method> all table <file> [offset <time>]

Parameters
----------

* ``group_method`` and ``group_id``: Select a group defined in :ref:`model.xyz <grouping_methods>`.
* ``Fx``, ``Fy``, and ``Fz``: Cartesian components of a constant force, in eV/Å, applied to each selected atom.
* ``add_force_file``: File containing a sequence of force vectors, in eV/Å, applied periodically to each selected atom.
  Its format is::

    N
    Fx(0) Fy(0) Fz(0)
    Fx(1) Fy(1) Fz(1)
    ...
    Fx(N-1) Fy(N-1) Fz(N-1)

  The first line gives the number of vectors, :math:`N\geq2`, followed by one vector per line.
  Vector 0 is used at the initial force evaluation (:math:`t=0`).
  At :math:`t=n\Delta t`, vector :math:`n\bmod N` is used.
* ``all table``: Read a nonperiodic force history for all groups of the selected grouping method.
  The first line of ``file`` contains ``N G interval components``.
  Here ``N`` is the number of samples (at least two), ``G`` is the number of groups,
  and ``interval`` is the positive time between samples in fs.
  Each of the next ``N`` lines gives per-atom forces in eV/Å in order of increasing group ID, starting at zero.
  For ``x``, ``y``, or ``z``, give one value per group. For ``xyz``, give one consecutive x, y, z triplet per group.

  GPUMD interpolates linearly between samples. The first sample is at zero.
  The optional nonnegative ``offset`` sets the starting time in the table in fs (default zero).
  The table must cover the initial and final force evaluations of the run.
  This mode requires classical MD with a fixed time step.

Output
------

None.

Examples
--------

Apply a constant force of 0.1 eV/Å along x to each atom in group 1 of grouping method 2::

  add_force 2 1 0.1 0 0

Apply a repeating force sequence to group 2 of grouping method 0::

  add_force 0 2 add_force.txt

For example, ``add_force.txt`` can contain three vectors::

  3
  0.10 0.00 0.00
  0.00 0.10 0.00
  0.00 0.00 0.10

Apply opposite pulses along z to two groups over 10 fs::

  time_step 1
  ensemble nve
  add_force 0 all table pulse.dat
  run 10

The file ``pulse.dat`` contains::

  3 2 5 z
   0.00  0.00
  -0.01  0.01
   0.00  0.00

The two groups receive equal and opposite total forces only if they contain the same number of atoms.
To split this run after four steps, use ``run 4`` above and continue with::

  ensemble nve
  add_force 0 all table pulse.dat offset 4
  run 6

Notes
-----

This command can be used multiple times for one run.
Repeat it before each subsequent run that requires the force.
