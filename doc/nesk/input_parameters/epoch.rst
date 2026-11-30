.. _kw_nesk_epoch:
.. index::
   single: epoch (keyword in nesk.in)

``epoch``
=========

This keyword sets the maximum number of training epochs.

Syntax
------

::

  epoch <number_of_epochs>

Parameters
----------

``<number_of_epochs>`` must be a positive integer.
The number of AdamW updates per epoch is estimated from the dataset and :ref:`batch size <kw_nesk_batch>` and printed at the start of training.
Training stops early if the automatic learning-rate scheduler reaches its minimum learning rate.

Default
-------

``epoch 500``

Examples
--------

::

  epoch 1000
