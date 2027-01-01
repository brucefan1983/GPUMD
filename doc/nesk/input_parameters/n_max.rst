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
See :ref:`l_max <kw_nesk_l_max>` for the angular-dimension limit.

Default
-------

``n_max 6 6``

Examples
--------

::

  n_max 8 4

Notes
-----

None.
