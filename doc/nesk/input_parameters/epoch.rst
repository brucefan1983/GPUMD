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
The number of AdamW updates per epoch is estimated from the dataset and :ref:`batch sizes <kw_nesk_batch>` and printed at the start of training.
Training can stop before this limit when the :ref:`plateau scheduler <kw_nesk_lr_scheduler>` reaches its minimum learning rate.

Default
-------

``epoch 100``

Examples
--------

::

  epoch 1000
