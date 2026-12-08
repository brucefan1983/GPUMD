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

The order is an integer from 0 to 12, inclusive. Its default is the structural angular
basis order (the second value of :ref:`basis_size <kw_basis_size>`). Each magnetic
radial channel has ``order + 1`` independent coefficients per ordered pair of elements.

Example
-------

::

  basis_size      8 8
  spin_basis_size 6

This uses seven basis functions per magnetic radial channel and nine per structural angular channel.
