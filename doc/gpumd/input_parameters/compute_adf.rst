.. _kw_compute_adf:
.. index::
   single: compute_adf (keyword in run.in)

``compute_adf``
===================

Calculate the angular distribution function (:term:`ADF`) for all atoms or selected species triples.

Syntax
------

::

  compute_adf <interval> <num_bins> <rc_min> <rc_max>
  compute_adf <interval> <num_bins> <itype> <jtype> <ktype> <min_j> <max_j> <min_k> <max_k> ...

Parameters
----------

* ``interval`` is the positive number of MD steps between samples.
* ``num_bins`` is the positive number of angular bins from 0° to 180°.
* The first form uses one radial window in Å for both neighbors of every center.
* In the second form, supply seven values per distribution.
  Specify the type of center I and neighbors J and K, then the radial windows for IJ and IK.
  Use the zero-based active types printed at initialization.

Each window accepts :math:`r_{\min}\le r<r_{\max}` with :math:`0\le r_{\min}<r_{\max}`.
Each periodic box thickness must exceed twice the largest outer radius.
For each center and distribution, a pair of distinct neighbors counts once if either assignment satisfies both type and distance criteria.

.. _adf_out:

Output
------

.. index::
   single: adf.out (output file)

Each sample appends a header with the zero-based MD step within the run and ``num_bins`` rows to ``adf.out``.
Column 1 gives angular bin centers :math:`(b+1/2)\Delta\theta` in degrees, with :math:`b` starting at 0 and :math:`\Delta\theta=180^\circ/\mathtt{num\_bins}`.
Bins include their lower edge and exclude their upper edge, except that the last includes 180°.

The remaining columns give the global ADF or one ADF per triple in input order.
Each column uses its own counts :math:`H_b` accumulated since the start of the run.
The probability density in degrees\ :sup:`-1` is

.. math::

   p_b=\frac{H_b}{\Delta\theta\sum_c H_c}.

A column with no valid angles contains zeros.

Examples
--------

Sample all angles with both neighbors within 1.2 Å::

   compute_adf 100 30 0.0 1.2

Request two distributions, for centers of type 0 and type 1, with different neighbor windows::

   compute_adf 500 50 0 1 1 0.0 1.2 0.0 1.3 1 0 1 0.0 1.2 0.0 1.3

Notes
-----

Path-integral runs use centroid positions.
