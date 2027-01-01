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
The number of AdamW updates per epoch is estimated from the dataset and :ref:`batch size <kw_nesk_batch>`.
Training can stop early when the learning rate reaches its minimum.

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
