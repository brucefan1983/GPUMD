.. _adf_out:
.. index::
   single: adf.out (output file)

``adf.out``
===========

:ref:`compute_adf <kw_compute_adf>` appends a header and ``num_bins`` rows at each sample.
The header gives the zero-based MD step within the run.

File format
-----------

Column 1 gives angular bin centers :math:`(b+1/2)\Delta\theta` in degrees, with :math:`b` starting at 0 and :math:`\Delta\theta=180^\circ/\mathtt{num\_bins}`.
Bins include their lower edge and exclude their upper edge, except that the last includes 180°.

The remaining columns give either the global ADF or one ADF per triple in input order.
Each column uses its own counts :math:`H_b` accumulated since the start of this run.
The probability density in degrees\ :sup:`-1` is

.. math::

   p_b=\frac{H_b}{\Delta\theta\sum_c H_c}.

A column with no valid angles contains zeros.
