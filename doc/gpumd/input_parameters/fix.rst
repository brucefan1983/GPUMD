.. _kw_fix:
.. index::
   single: fix (keyword in run.in)

``fix``
===========

Hold a group of atoms fixed along selected Cartesian axes during integration or energy minimization.
Fixed coordinates still follow the affine deformation of the cell.

Syntax
------

::

  fix [<grouping_method>] <group_label> [<axes>]

Parameters
----------

Select a group defined in :ref:`model.xyz <grouping_methods>`.
The grouping method defaults to 0.
Choose ``x``, ``y``, ``z``, ``xy``, ``xz``, ``yz`` or ``xyz`` (default) for ``axes``.

Output
------

None.

Examples
--------

Fix group 0 using the default grouping method 0::

  fix 0

Fix group 2 using grouping method 1::

  fix 1 2

Fix only the z coordinates of group 0::

  fix 0 z

Notes
-----

* For energy minimization, specify ``fix`` before :ref:`minimize sd <kw_minimize>` or ``minimize fire``.
  Both fixed-cell and variable-cell FIRE respect the constraint.
  The convergence check excludes force components along the fixed directions of the selected atoms.
  To constrain only the subsequent MD run, place ``fix`` after minimization.
* A new ``fix`` command replaces the previous one.
  The constraint remains active until the end of the next :ref:`run <kw_run>`.
* The temperature in ``dump_thermo``, ``compute`` and ``compute_chunk`` excludes fixed velocity components.
  The temperature profile in ``dump_shock_nemd`` still uses three components per atom.
* With lattice dynamics disabled, spin ensembles ignore ``fix`` and reject ``move`` and ``correct_velocity``.
* When used with :ref:`move <kw_move>`, the fixed and moving groups must be different and must use the same grouping method.
* A group that is thermostatted relative to its center of mass must contain at least two atoms with the same free directions throughout the group.
* For group-based Langevin heat baths (``heat_lan``), the source and sink groups must each have at least one free degree of freedom.
