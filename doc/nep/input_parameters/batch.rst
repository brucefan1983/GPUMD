.. _kw_batch:
.. index::
   single: batch (keyword in nep.in)

``batch``
=============

Set the target number of structures per :ref:`optimization <nep_optimization_procedure>` batch.

Syntax
------

::

  batch <batch_size>

Parameters
----------

Give a positive integer (default 1000).
A value at least as large as the training set selects the full set.
Ungrouped training structures are split as evenly as possible across batches.
All :ref:`magnetic response groups <kw_lambda_spin_response>` are evaluated together regardless of batch size.

Output
------

None.

Examples
--------

Split 10 ungrouped structures into batches of 4, 3 and 3::

  batch 4

Notes
-----

Start with 100–1000 structures.
Smaller batches reduce memory use and work per generation.
Try larger batches if the training RMSE fluctuates persistently or GPU utilization is low.
See :ref:`lambda_d <kw_lambda_d>` for groups that must stay together.
