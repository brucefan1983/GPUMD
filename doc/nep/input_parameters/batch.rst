.. _kw_batch:
.. index::
   single: batch (keyword in nep.in)

``batch``
=============

Set the number of training structures per :ref:`optimization <nep_optimization_procedure>` batch.

Syntax
------

::

  batch <batch_size>

Parameters
----------

Give a positive integer (default 1000).
A value at least as large as the training set selects the full set.
:ref:`response.xyz <response_xyz>` uses separate batches.

Output
------

None.

Examples
--------

::

  batch 1000

Notes
-----

Start with 100–1000 structures.
Smaller batches reduce memory use and work per generation.
Try larger batches if the training RMSE fluctuates persistently or GPU utilization is low.
See :ref:`lambda_d <kw_lambda_d>` for groups that must stay together.
