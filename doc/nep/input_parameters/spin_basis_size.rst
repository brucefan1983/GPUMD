.. _kw_spin_basis_size:
.. index::
   single: spin_basis_size (keyword in nep.in)

``spin_basis_size``
===================

For ``model nep_spin``, this keyword sets the Chebyshev order of the magnetic radial expansion.

Syntax
------

::

  spin_basis_size <order>

Parameters
----------

Give an integer from 0 to 12.
The default is the second value of :ref:`basis_size <kw_basis_size>`.
Each magnetic radial channel has ``order + 1`` independent coefficients per ordered pair of elements.

Output
------

None.

Examples
--------

Use seven magnetic and nine structural angular basis functions::

  basis_size      8 8
  spin_basis_size 6

Notes
-----

None.
