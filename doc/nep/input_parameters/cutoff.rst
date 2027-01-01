.. _kw_cutoff:
.. index::
   single: cutoff (keyword in nep.in)

``cutoff``
==============

Set the radial and angular cutoff distances after :ref:`type <kw_type>`.

Syntax
------

::

  cutoff <radial> <angular>
  cutoff <radial_1> <angular_1> ... <radial_N> <angular_N>

Parameters
----------

Give one pair of cutoffs for all elements (default ``8 4``) or one pair per element in ``type`` order.
Each pair must satisfy :math:`3 \le r_\mathrm{angular}\le r_\mathrm{radial}\le 100` in Å.
For unlike elements, each cutoff is the arithmetic mean of the corresponding element values.

Output
------

None.

Examples
--------

For Si and C, the following settings give Si–C cutoffs of 5.5 and 4 Å::

  type 2 Si C
  cutoff 6 4 5 4

Notes
-----

None.
