.. _kw_fix:
.. index::
   single: fix (keyword in run.in)

``fix``
===========

Hold a group of atoms fixed during integration.
With :ref:`deform <kw_deform>`, ``npt_ber`` or ``npt_scr``, their positions follow the affine deformation of the cell.

Syntax
------

::

  fix [<grouping_method>] <group_label>

Parameters
----------

Select a group defined in :ref:`model.xyz <grouping_methods>`.
The grouping method defaults to 0.

Output
------

None.

Examples
--------

Fix group 0 using the default grouping method 0::

  fix 0

Fix group 2 using grouping method 1::

  fix 1 2

Notes
-----

* To hold a group fixed during energy minimization, specify ``fix`` before :ref:`minimize sd <kw_minimize>`. Ordinary FIRE ignores this constraint.
* The constraint remains active until the end of the next :ref:`run <kw_run>`. Repeat ``fix`` for each subsequent run that requires it.
* When used with :ref:`move <kw_move>`, the fixed and moving groups must be different and must use the same grouping method.
* For local Langevin heat baths (``heat_lan``), keep the fixed atoms outside the heat source and sink.
