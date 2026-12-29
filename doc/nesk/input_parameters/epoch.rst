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

``<number_of_epochs>`` must be a positive integer no smaller than the number of bands selected by :ref:`band_range <kw_nesk_band_range>`.
Training starts with the lowest selected band and adds one band per epoch until the full selected band range is reached.
The number of AdamW updates per epoch is estimated from the dataset and :ref:`batch size <kw_nesk_batch>`.
After this stage, training stops early if the automatic learning-rate scheduler reaches its minimum learning rate.

Default
-------

``epoch 500``

Examples
--------

::

  epoch 1000

Notes
-----

None.
