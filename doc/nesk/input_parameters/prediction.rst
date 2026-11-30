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

* ``0`` trains a model using ``train.xyz`` and, if present, monitors ``test.xyz``.
* ``1`` reads :ref:`nesk.txt <nesk_txt>` and predicts the bands for all structures in ``train.xyz``.
  Reference bands may be supplied for comparison or omitted.
  With reference bands, the prediction RMSE and MAE in eV are printed to the screen.
  The results are written to :ref:`band_train.out <nesk_band_out>`.

In prediction mode the model architecture, parameters, descriptor scalers, and energy shift are read from ``nesk.txt``.
The only optional control in ``nesk.in`` is :ref:`band_range <kw_nesk_band_range>`.
Prediction uses the default k-point chunk size of 32 and equal weights for all selected bands.
Model architecture and training-only keywords must be omitted.

Default
-------

``prediction 0``

Examples
--------

::

  prediction 1

Notes
-----

Prediction reads its structures from ``train.xyz`` and does not read ``test.xyz``.
It evaluates all supplied k-points and the :ref:`selected band window <kw_nesk_band_range>`.
If no band range is specified, all bands common to the model capacities of the input structures are predicted, limited also by the available reference bands when present.
