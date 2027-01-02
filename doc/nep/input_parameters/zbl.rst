.. _kw_zbl:
.. index::
   single: zbl (keyword in nep.in)

``zbl``
===========

Add short-range :term:`ZBL` repulsion [Ziegler1985]_ to the energy, e.g., for ion irradiation or extreme compression.

Syntax
------

::

  zbl <cutoff>

Parameters
----------

Give the outer cutoff in Å (1 to 4).
Universal ZBL applies in full up to half this distance and switches smoothly to zero at the outer cutoff.
For element-dependent cutoffs, see :ref:`use_typewise_cutoff_zbl <kw_use_typewise_cutoff_zbl>`.
Omit ``zbl`` to disable the correction.

ZBL applies to energy models only.
For NEP-spin, use universal ZBL and remove ``zbl.in``.
The correction contributes to energy, forces and virial only.

Flexible ZBL
^^^^^^^^^^^^

.. only:: html

   .. index:: !zbl.in

For ``model nep`` with up to 10 elements, supply ``zbl.in`` alongside the ``zbl`` keyword.
The file overrides the required cutoff argument.
Prediction reads ZBL parameters from :ref:`nep.txt <nep_txt>`.
``gnep`` reads ``zbl.in`` with the same limit of 10 elements.

For :math:`n` elements, write :math:`n(n+1)/2` lines in pair order
:math:`(1,1),(1,2),\ldots,(1,n),(2,2),\ldots,(n,n)` following :ref:`type <kw_type>`.
Each line gives the inner and outer cutoffs in Å
(:math:`0 \le r_\mathrm{inner} < r_\mathrm{outer}`), followed by the eight coefficients
:math:`a_1,\ldots,a_8` of
:math:`\phi(x)=\sum_{k=1}^4 a_{2k-1}\exp(-a_{2k}x)`.

Output
------

None.

Examples
--------

::

  zbl 2.5

Notes
-----

During training, each effective outer ZBL cutoff, including any pair-specific value, must be at most the corresponding :ref:`angular cutoff <kw_cutoff>`.
``gnep`` applies the same limit to ``zbl.in``.
Prediction with ``nep`` prints a warning instead, and the ZBL is cut off at the angular cutoff.
