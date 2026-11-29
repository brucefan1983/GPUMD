.. _kw_nesk_basis_size:
.. index::
   single: basis_size (keyword in nesk.in)

``basis_size``
==============

This keyword sets the maximum orders of the radial basis expansions used to construct the descriptors.

Syntax
------

::

  basis_size <basis_size_radial> <basis_size_angular>

Parameters
----------

Both values are integers in the range 0 to 16.
An order of :math:`N_\mathrm{bas}` gives :math:`N_\mathrm{bas}+1` basis functions.
The expansion coefficients are trainable parameters for each ordered pair of center and neighbor species.

Default
-------

``basis_size 6 6``

Examples
--------

::

  basis_size 8 8

Notes
-----

This setting controls the descriptor expansions; :ref:`basis <kw_nesk_basis>` selects the atomic orbitals.
