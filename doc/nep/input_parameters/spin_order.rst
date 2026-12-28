.. _kw_spin_order:
.. index::
   single: spin_order (keyword in nep.in)

``spin_order``
===================

This keyword sets the maximum polynomial degree of primitive spin inputs.

Syntax
------

::

  spin_order <order>

Parameters
----------

The range is 1--4 and the default is 2. Order 2 includes spin vectors,
squared magnitudes, and rank-2 spin tensors
when permitted by :ref:`spin_l_max <kw_spin_l_max>`. Order 4 also includes
cubic and quartic spin inputs.

The network combines these inputs nonlinearly, so the final energy can contain higher-order terms.
See :ref:`nep_spin_contractions`.

Output
------

None.

Examples
--------

::

  spin_order 2

Notes
-----

None.
