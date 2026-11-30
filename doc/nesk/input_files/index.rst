.. _nesk_input_files:
.. index::
   single: nesk input files

Input files
===========

Run ``nesk`` from a directory containing:

* :ref:`nesk.in <nesk_in>`: the model and training or prediction settings.
* :ref:`train.xyz <nesk_train_test_xyz>`: the structures, k-points, and reference bands for training.

An optional :ref:`test.xyz <nesk_train_test_xyz>` supplies a separate test set.

For :ref:`prediction <kw_nesk_prediction>`, also provide the trained :ref:`nesk.txt <nesk_txt>` model.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   nesk_in
   train_test_xyz
