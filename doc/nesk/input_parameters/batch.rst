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
The k-point count is capped by the number of k-points in the selected structure.
Structures and k-points are drawn from shuffled sequences controlled by :ref:`seed <kw_nesk_seed>`.
Use at least two distinct k-points per batch to include the :ref:`dispersion term <nesk_model>`.

Default
-------

``batch 32``

Examples
--------

::

  batch 64

Notes
-----

None.
