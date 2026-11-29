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
  The results are written to :ref:`band_train.out <nesk_band_out>`.

For prediction, the model settings in ``nesk.in`` must match those saved in ``nesk.txt``.
The simplest setup retains the training input and changes ``prediction`` to 1.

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
It evaluates the full :ref:`selected band window <kw_nesk_band_range>`.
