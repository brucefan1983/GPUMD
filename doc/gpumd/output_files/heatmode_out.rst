.. _heatmode_out:
.. index::
   single: heatmode.out (output file)

``heatmode.out``
================

The :ref:`compute_gkma <kw_compute_gkma>` command appends one block of modal heat currents per sample.

File format
-----------

Each row sums the contributions of one bin in eV\ :sup:`3/2` amu\ :sup:`-1/2`.
Bins appear in increasing mode or frequency order.
The five columns are :math:`J_x^{\rm in}, J_x^{\rm out}, J_y^{\rm in}, J_y^{\rm out}, J_z`.
Add the in-plane and out-of-plane terms for the full contribution along :math:`x` or :math:`y`.

To obtain the running conductivity of bin :math:`b` in direction :math:`\alpha`, correlate its current with the total potential heat current [Lv2016]_ [Gabourie2021]_:

.. math::

   \kappa_{\alpha\alpha,b}(t) = \frac{1}{k_{\rm B} T^2 V}
   \int_0^t \langle J_{\alpha,b}(t')J_{\alpha}(0)\rangle\,dt'.

Here :math:`T` is the temperature and :math:`V` the cell volume.
If all atoms and modes are included, sum the bin currents at each sample to obtain :math:`J_{\alpha}`.
