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
* ``1`` reads :ref:`nesk.txt <nesk_txt>`, predicts bands at every k-point in ``train.xyz`` and writes :ref:`band_train.out <nesk_band_out>`.
  With reference bands, the screen also shows RMSE and MAE in eV.

For independent testing, use a separate prediction directory.
The only optional keyword is :ref:`band_range <kw_nesk_band_range>`.
Specify the training range to evaluate the same bands.
Prediction gives all selected bands equal weights.

Default
-------

``prediction 0``

Examples
--------

::

  prediction 1
