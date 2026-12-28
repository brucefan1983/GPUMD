.. _kw_nesk_prediction:
.. index::
   single: prediction (keyword in nesk.in)

``prediction``
==============

This keyword selects training or prediction with a saved NeSK model.

Syntax
------

::

  prediction <mode>

Parameters
----------

* ``0`` trains on :ref:`train.xyz <nesk_train_xyz>`.
* ``1`` reads the model and its settings from :ref:`nesk.txt <nesk_txt>`, predicts bands at every k-point in ``train.xyz`` and writes :ref:`band_train.out <nesk_band_out>`.
  Reference bands are optional. If supplied, the screen also shows RMSE and MAE in eV.

For independent testing, use a separate prediction directory.
Include only ``prediction 1`` and an optional :ref:`band_range <kw_nesk_band_range>` in ``nesk.in``.
Repeat the training range to evaluate the same bands.
Prediction gives all selected bands equal weights.

Default
-------

``prediction 0``

Examples
--------

::

  prediction 1
