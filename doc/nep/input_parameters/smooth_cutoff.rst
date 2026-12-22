.. _kw_smooth_cutoff:
.. index::
   single: smooth_cutoff (keyword in nep.in)

``smooth_cutoff``
=================

This keyword selects the continuity order :math:`p` of the cutoff envelope :math:`f_\mathrm{c}(r)` applied to the :term:`NEP` radial, angular, and ZBL pair terms.

Syntax
------

::

  smooth_cutoff <order>

Parameters
----------

``<order>`` is an integer from ``1`` to ``4`` (default ``1``):

* ``1`` (default): standard :math:`C^1` cosine envelope, :math:`f_\mathrm{c}(x) = \tfrac{1}{2}[1 + \cos(\pi x)]`.
* ``2``: :math:`C^2` quintic polynomial smoothstep, :math:`f_\mathrm{c}(x) = t^3 (1 + 3x + 6x^2)`.
* ``3``: :math:`C^3` septic polynomial smoothstep, :math:`f_\mathrm{c}(x) = t^4 (1 + 4x + 10x^2 + 20x^3)`.
* ``4``: :math:`C^4` nonic polynomial smoothstep, :math:`f_\mathrm{c}(x) = t^5 (1 + 5x + 15x^2 + 35x^3 + 70x^4)`.

For radial and angular terms, :math:`x = r / r_\mathrm{c}` and :math:`t = (r_\mathrm{c} - r) / r_\mathrm{c}` on :math:`[0, r_\mathrm{c}]`.
For the piecewise ZBL transition on :math:`[r_1, r_2]`, :math:`x = (r - r_1)/(r_2 - r_1)` and :math:`t = (r_2 - r)/(r_2 - r_1)`, joining :math:`f_\mathrm{c}(r_1) = 1` and :math:`f_\mathrm{c}(r_2) = 0` with vanishing derivatives through order :math:`p`.

Output
------

When ``<order> > 1``, ``nep.txt`` records ``smooth_cutoff <order>`` in the header.
When ``<order> == 1`` (default), the field is omitted so ``nep.txt`` remains unchanged for legacy readers.

Examples
--------

::

  smooth_cutoff 3

Notes
-----

* For order :math:`p`, the cutoff envelope joins continuously through derivative order :math:`p` at the cutoff boundary (:math:`f_\mathrm{c}^{(k)}(r_\mathrm{c}) = 0` for :math:`0 \le k \le p`); derivative order :math:`p + 1` can still jump across :math:`r_\mathrm{c}` (for example, ``smooth_cutoff 2`` eliminates the jump in :math:`\partial^2 E / \partial r^2` while ``smooth_cutoff 3`` also makes :math:`\partial^3 E / \partial r^3` continuous across :math:`r_\mathrm{c}`).
* This option applies only to NEP-family radial, angular, and ZBL envelopes. ``nep_spin`` rejects ``smooth_cutoff > 1``; GNEP, DFT-D3, and long-range electrostatic or dispersion terms retain their own cutoff/damping functions.
* Models using ``smooth_cutoff > 1`` must be trained with that setting and evaluated with readers supporting the ``smooth_cutoff`` field. Keep the same ``smooth_cutoff`` value in ``nep.in`` when resuming from ``nep.restart`` (which stores parameter vectors and energy references only).
