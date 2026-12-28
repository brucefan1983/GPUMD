.. _kw_spin_n_max:
.. index::
   single: spin_n_max (keyword in nep.in)

``spin_n_max``
==============

For ``model nep_spin``, this keyword sets the maximum magnetic radial channel index.

Syntax
------

::

  spin_n_max <n_max>

Parameters
----------

The index ranges from 0 to 8 and defaults to 2.
Each ordered element pair has ``spin_n_max + 1`` independent radial channels. Each channel uses the basis set by
:ref:`spin_basis_size <kw_spin_basis_size>`. See :ref:`nep_spin_dimensions`
for the resulting descriptor dimension.

Output
------

None.

Examples
--------

::

  spin_n_max      2
  spin_basis_size 8

This gives three radial channels and nine coefficients per channel, or 27
magnetic radial coefficients per ordered element pair.

Notes
-----

None.
