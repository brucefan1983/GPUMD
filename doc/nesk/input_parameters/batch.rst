.. _kw_nesk_batch:
.. index::
   single: batch (keyword in nesk.in)

``batch``
=========

This keyword sets the number of structures and k-points sampled for each AdamW update.

Syntax
------

::

  batch <structure_batch> <k_batch>

Parameters
----------

Both values must be positive integers.
The structure count is capped by the number of training structures.
For each selected structure, the k-point count is capped by its own number of k-points.
Structures and k-points are drawn from shuffled sequences controlled by :ref:`seed <kw_nesk_seed>`.

Let :math:`N_s` be the number of training structures, :math:`N_{k,s}` the number of k-points in structure :math:`s`, :math:`B_s=\min(\mathrm{structure\_batch},N_s)`, and :math:`B_{k,s}=\min(\mathrm{k\_batch},N_{k,s})`.
The number of updates per epoch is

.. math::

   N_\mathrm{step}=\left\lceil\frac{\sum_s N_{k,s}}{B_s\left(N_s^{-1}\sum_s B_{k,s}\right)}\right\rceil.

This is an estimate based on the number of sampled structure-k-point pairs; the shuffled sequences continue across epoch boundaries.

Default
-------

``batch 1 32``

Examples
--------

::

  batch 4 32

Notes
-----

Final outputs and test-set errors use all structures and all their k-points.
In prediction mode, ``<k_batch>`` controls the eigensolver chunk size while all input k-points are evaluated.
