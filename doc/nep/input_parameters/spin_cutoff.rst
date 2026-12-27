.. _kw_spin_cutoff:
.. index::
   single: spin_cutoff (keyword in nep.in)

``spin_cutoff``
====================

This keyword sets the magnetic cutoff distance in Å.

Syntax
------

::

  spin_cutoff <cutoff>
  spin_cutoff <cutoff_type_1> ... <cutoff_type_N>

Parameters
----------

After :ref:`type <kw_type>`, give a common value or one per element in the same order.
Use finite values from 3 Å to the structural radial :ref:`cutoff <kw_cutoff>` (default).
The magnetic cutoff for a pair is the arithmetic mean of the two element values.

Output
------

None.

Examples
--------

For Fe–Fe, Fe–Ge and Ge–Ge magnetic cutoffs of 4, 5 and 6 Å, respectively, use::

  type 2 Fe Ge
  cutoff 6 5
  spin_cutoff 4 6

Notes
-----

None.
