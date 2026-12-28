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
For a fine-tuned model, remove the :ref:`fine_tune <kw_fine_tune>` line from the copy of ``nep.in``.
Save the evaluation structures there as :ref:`train.xyz <train_test_xyz>` and set the following in ``nep.in``::

  prediction 1

Notes
-----

Only ``train.xyz`` is evaluated. If present, ``test.xyz`` is also checked at startup.
