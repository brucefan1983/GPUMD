.. _kw_nesk_n_max:
.. index::
   single: n_max (keyword in nesk.in)

``n_max``
=========

This keyword sets the maximum radial orders of the two-body and three-body descriptor components.

Syntax
------

::

  n_max <n_max_radial> <n_max_angular>

Parameters
----------

Both values are integers in the range 0 to 16.
There are :math:`n_\mathrm{max}^\mathrm{R}+1` radial components and :math:`(n_\mathrm{max}^\mathrm{A}+1)l_\mathrm{max}` angular components.
The angular dimension must not exceed 90.
See :ref:`l_max <kw_nesk_l_max>` for the angular order.

Default
-------

``n_max 6 6``

Examples
--------

::

  n_max 6 6

Notes
-----

These values count descriptor components.
The radial basis expansion orders are set separately with :ref:`basis_size <kw_nesk_basis_size>`.
