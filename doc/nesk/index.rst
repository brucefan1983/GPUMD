.. _nesk_executable:
.. index::
   single: nesk executable

nesk executable
***************

Use ``nesk`` to train a :ref:`Neural Slater-Koster model <nesk_model>` or predict electronic bands.

1. Prepare :ref:`train.xyz <nesk_train_xyz>` with structures, k-points and reference bands.
2. Select the species, orbital basis and training settings in :ref:`nesk.in <nesk_in>`.
3. Run ``nesk`` in the input directory.
4. Check :ref:`loss.out <nesk_loss_out>` and :ref:`band_train.out <nesk_band_out>`. Training saves the model in :ref:`nesk.txt <nesk_txt>`.

For prediction, provide ``nesk.txt`` and set :ref:`prediction 1 <kw_nesk_prediction>` in ``nesk.in``.
Reference bands in ``train.xyz`` are then optional.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   model
   input_files/index
   input_parameters/index
   output_files/index
