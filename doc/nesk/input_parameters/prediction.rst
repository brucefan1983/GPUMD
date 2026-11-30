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

``<mode>`` must be 0 or 1.

* ``0`` trains a model using ``train.xyz``.
* ``1`` reads :ref:`nesk.txt <nesk_txt>` and predicts bands at all supplied k-points in ``train.xyz``.
  Reference bands may be supplied for comparison or omitted.
  With reference bands, the prediction RMSE and MAE in eV are printed to the screen.
  The results are written to :ref:`band_train.out <nesk_band_out>`.

In prediction mode, ``nesk.in`` accepts only ``prediction 1`` and an optional :ref:`band_range <kw_nesk_band_range>`.
All selected bands have equal weights.
To assess a trained model on independent data, supply those data as ``train.xyz`` in a separate prediction directory.
To evaluate the same band range used in training, specify the same ``band_range`` in prediction mode.
A wider band range can be selected to assess the extrapolation capability of the model.

Default
-------

``prediction 0``

Examples
--------

::

  prediction 1
