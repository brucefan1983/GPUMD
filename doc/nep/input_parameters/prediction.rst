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

Output
------

The predicted and reference quantities are written to the corresponding ``*_train.out`` files listed under :doc:`../output_files/index`.

Examples
--------

Copy ``nep.txt`` and the training ``nep.in`` to a separate directory.
Save the evaluation structures there as :ref:`train.xyz <train_test_xyz>` and set the following in ``nep.in``::

  prediction 1

The `PbTe prediction example <https://github.com/brucefan1983/GPUMD/tree/master/examples/nep_prediction>`_ includes a trained model and all input files.

Notes
-----

None.
