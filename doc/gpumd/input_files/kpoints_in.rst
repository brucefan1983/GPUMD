.. _kpoints_in:
.. index::
   single: kpoints.in

k-points (``kpoints.in``)
=========================

This file specifies the k points for :ref:`compute_phonon <kw_compute_phonon>`.

File format
-----------

Give one point per line. The first three columns are fractional coordinates in the reciprocal basis of the cell before replication.
The fourth column is a label.

.. code::

 k_x k_y k_z label

For a single point, use ``0 0 0 G``. A single-point calculation always gives the modes at :math:`\Gamma`.
For a dispersion, list at least two points per path. Each segment between consecutive points is divided into 100 equal intervals.
Separate disconnected paths with a blank line.

Example
-------

Two disconnected paths, each with a single segment::

   0 0 0 G
   0.5 0 0.5 X

   0.375 0.375 0.75 K
   0 0 0 G

This gives 201 points. The path length excludes the gap between X and K.
The first row after X is 1% of the way from K to G. There is no separate row for K.
