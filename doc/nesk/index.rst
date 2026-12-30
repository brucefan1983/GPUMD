.. _nesk_executable:
.. index::
   single: nesk executable

nesk executable
***************

Use ``nesk`` to train a :ref:`Neural Slater-Koster model <nesk_model>` or predict electronic bands.

Prepare :ref:`train.xyz <nesk_train_xyz>` with structures and k-points.

* For training, include reference bands in ``train.xyz`` and specify the species and training settings in :ref:`nesk.in <nesk_in>`.
* For :ref:`prediction <kw_nesk_prediction>`, use a saved :ref:`nesk.txt <nesk_txt>` model and set ``prediction 1`` in ``nesk.in``. Reference bands are optional.

Run ``nesk`` in the input directory and read the bands in :ref:`band_train.out <nesk_band_out>`.
Training also writes :ref:`loss.out <nesk_loss_out>` and ``nesk.txt``.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   model
   input_files/index
   input_parameters/index
   output_files/index
