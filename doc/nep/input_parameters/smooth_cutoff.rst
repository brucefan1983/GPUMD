.. _kw_smooth_cutoff:
.. index::
   single: smooth_cutoff (keyword in nep.in)

``smooth_cutoff``
=================

Set the continuity order of the radial, angular and ZBL cutoff functions.

Syntax
------

::

  smooth_cutoff <order>

Parameters
----------

Choose ``1`` (default, cosine) or ``2``, ``3`` or ``4`` (polynomials of degree 5, 7 or 9, respectively).
Order :math:`p` makes the cutoff and its first :math:`p` derivatives continuous at the boundaries.
For example, use at least ``2`` for continuity of second derivatives across the cutoff.
NEP-spin requires ``1``.

Output
------

For orders above 1, the :ref:`nep.txt <nep_txt>` header includes ``smooth_cutoff <order>``.

Examples
--------

::

  smooth_cutoff 3

Notes
-----

Keep the training value when resuming or evaluating a model. For orders above 1, use a reader that supports ``smooth_cutoff``.
