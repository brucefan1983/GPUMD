.. _kw_use_typewise_cutoff_zbl:
.. index::
   single: use_typewise_cutoff_zbl (keyword in nep.in)

``use_typewise_cutoff_zbl``
===============================

Reduce the outer cutoff of universal :ref:`ZBL <kw_zbl>` for small atoms.

Syntax
------

::

  use_typewise_cutoff_zbl [<factor>]

Parameters
----------

Use a dimensionless factor of at least 0.5 (default 0.7).
The pair cutoff is the smaller of the global cutoff and the factor times the sum of the two covalent radii.
The inner cutoff is zero.
Omit this keyword to keep the global cutoffs.

Output
------

None.

Examples
--------

::

  zbl 2.5
  use_typewise_cutoff_zbl 0.7

Notes
-----

None.
