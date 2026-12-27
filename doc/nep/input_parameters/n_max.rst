.. _kw_n_max:
.. index::
   single: n_max (keyword in nep.in)

``n_max``
=============

This keyword sets the maximum radial-function indices for radial and angular descriptors [Fan2022b]_.

Syntax
------

::

  n_max <n_max_R> <n_max_A>

Parameters
----------

The radial index ``n_max_R`` ranges from 0 to 12 and the angular index ``n_max_A`` from 0 to 8.
Both default to 6. Indices start at zero.

Output
------

None.

Examples
--------

::

  n_max 6 6

Notes
-----

This example gives seven radial components and seven components per angular block.
:ref:`l_max <kw_l_max>` determines the number of angular blocks.
:ref:`basis_size <kw_basis_size>` controls the expansion of each radial function.
