.. _kw_prediction:
.. index::
   single: prediction (keyword in nep.in)

``prediction``
==================

Evaluate a saved :ref:`nep.txt <nep_txt>` model on ``train.xyz``.

Syntax
------

::

  prediction <mode>

Parameters
----------

Use ``0`` for training (default) or ``1`` for prediction.
For prediction, match the model settings and element order in ``nep.in`` to ``nep.txt``.
Only ``train.xyz`` is evaluated.

Output
------

The predicted and reference quantities are written to the corresponding ``*_train.out`` files listed under :doc:`../output_files/index`.

Examples
--------

To evaluate a model, include::

  prediction 1

Notes
-----

Use a separate prediction directory. If present, ``test.xyz`` is still read and checked at startup.
