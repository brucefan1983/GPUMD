.. _kw_basis_size:
.. index::
   single: basis_size (keyword in nep.in)

``basis_size``
==================

This keyword sets the maximum Chebyshev orders used to expand the radial functions [Fan2022b]_.

Syntax
------

::

  basis_size <N_bas_R> <N_bas_A>

Parameters
----------

The radial order ``N_bas_R`` ranges from 0 to 16 and the angular order ``N_bas_A`` from 0 to 12.
Both default to 8.

Output
------

None.

Examples
--------

::

  basis_size 8 8

Notes
-----

Order 8 gives nine basis functions.
With :ref:`n_max <kw_n_max>` set to ``6 6``, each ordered element pair has :math:`7 \times 9 + 7 \times 9 = 126` fitted descriptor coefficients in the standard NEP model.
