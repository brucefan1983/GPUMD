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
* ``1`` reads :ref:`nesk.txt <nesk_txt>` and predicts bands at all supplied k-points in ``train.xyz``.
  Reference bands may be supplied for comparison or omitted.
  With reference bands, the prediction RMSE and MAE in eV are printed to the screen.
  The results are written to :ref:`band_train.out <nesk_band_out>`.

In prediction mode, ``nesk.in`` accepts only ``prediction 1`` and an optional :ref:`band_range <kw_nesk_band_range>`.
All selected bands have equal weights; ``test.xyz`` is not read.

Default
-------

``prediction 0``

Examples
--------

::

  prediction 1
