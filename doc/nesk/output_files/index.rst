.. _nesk_output_files:
.. index::
   single: nesk output files

Output files
============

Training writes the band file and model at the end of the run using the final parameters.
:ref:`Prediction <kw_nesk_prediction>` writes only ``band_train.out``.
Each run replaces the files it writes and leaves other files unchanged.

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 35 65

   * - File
     - Contents
   * - :ref:`loss.out <nesk_loss_out>`
     - One row of training metrics per epoch.
   * - :ref:`nesk.txt <nesk_txt>`
     - Trained model and descriptor scalers for prediction.
   * - :ref:`band_train.out <nesk_band_out>`
     - Predicted bands and any supplied reference bands at all k-points in ``train.xyz``.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   loss_out
   nesk_txt
   band_out
