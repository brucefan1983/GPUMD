.. _nesk_input_files:
.. index::
   single: nesk input files

Input files
===========

Run ``nesk`` from a directory containing:

* :ref:`nesk.in <nesk_in>`: the model and training or prediction settings.
* :ref:`train.xyz <nesk_train_test_xyz>`: the structures, k-points, and reference bands for training.

An optional :ref:`test.xyz <nesk_train_test_xyz>` supplies a separate test set.
It is evaluated after each epoch and does not enter parameter updates, descriptor scaling, or learning-rate decisions.
If it is absent, training proceeds without test-set evaluation.

For :ref:`prediction <kw_nesk_prediction>`, also provide the trained :ref:`nesk.txt <nesk_txt>` model.
The structures and k-points to evaluate are read from ``train.xyz``; reference bands are optional in this mode, and ``test.xyz`` is not read.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   nesk_in
   train_test_xyz
