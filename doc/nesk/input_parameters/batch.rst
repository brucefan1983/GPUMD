.. _kw_nesk_batch:
.. index::
   single: batch (keyword in nesk.in)

``batch``
=========

This keyword sets the number of k-points sampled from a single structure for each AdamW update.

Syntax
------

::

  batch <k_batch>

Parameters
----------

The value must be a positive integer.
Each update selects one structure, and the k-point count is capped by its number of k-points.
Structures and k-points are drawn from shuffled sequences controlled by :ref:`seed <kw_nesk_seed>`.

Let :math:`N_s` be the number of training structures, :math:`N_{k,s}` the number of k-points in structure :math:`s`, and :math:`B_{k,s}=\min(\mathrm{k\_batch},N_{k,s})`.
The number of updates per epoch is

.. math::

   N_\mathrm{step}=\left\lceil\frac{\sum_s N_{k,s}}{N_s^{-1}\sum_s B_{k,s}}\right\rceil.

This is an estimate based on the number of sampled structure-k-point pairs; the shuffled sequences continue across epoch boundaries.

Default
-------

``batch 32``

Examples
--------

::

  batch 64

Notes
-----

Final outputs and test-set errors use all structures and all their k-points.
This keyword is only accepted in training mode.
Prediction uses a fixed k-point chunk size of 32.
