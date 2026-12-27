.. _kappamode_out:
.. index::
   single: kappamode.out (output file)

``kappamode.out``
=================

The :ref:`compute_hnema <kw_compute_hnema>` command appends one block of modal conductivities per output interval.

File format
-----------

Each row gives the contribution of one bin in W/(m K), averaged over the output interval.
Bins appear in increasing mode or frequency order.
For a positive field along :math:`\nu`, the five columns are
:math:`\kappa_{x\nu}^{\rm in}, \kappa_{x\nu}^{\rm out}, \kappa_{y\nu}^{\rm in}, \kappa_{y\nu}^{\rm out}, \kappa_{z\nu}`.
Add the in-plane and out-of-plane terms for the full contribution along :math:`x` or :math:`y`.

For bin :math:`b`, the conductivity is [Gabourie2021]_

.. math::

   \kappa_{\mu\nu,b} = \frac{\langle J_{\mu,b}\rangle}{T V F_{\rm e}}.

Here :math:`J_{\mu,b}` is the bin's potential heat current, :math:`T` the target temperature,
:math:`V` the full cell volume and :math:`F_{\rm e}` the field magnitude.
