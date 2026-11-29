.. _nesk_output_files:
.. index::
   single: nesk output files

Output files
============

Training produces the following files in the run directory.
The band files and model are written when training finishes, using the final parameters.

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 35 65

   * - File
     - Contents
   * - :ref:`loss.out <nesk_loss_out>`
     - One row of training metrics per epoch, with test errors when ``test.xyz`` is supplied.
   * - :ref:`nesk.txt <nesk_txt>`
     - Trained model and descriptor scalers for prediction.
   * - :ref:`band_train.out <nesk_band_out>`
     - Predicted and reference bands for all training structures and k-points.
   * - :ref:`band_test.out <nesk_band_out>`
     - Predicted and reference bands for all test structures and k-points, when ``test.xyz`` is supplied.

In :ref:`prediction mode <kw_nesk_prediction>`, ``nesk.txt`` is read and ``band_train.out`` is written for the structures in ``train.xyz``.
Reference columns are included only when the prediction data contain reference bands.
Prediction does not write ``loss.out`` or update ``nesk.txt``.
Files written by a run replace existing files with the same names; files that the run does not write can remain from an earlier run.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   loss_out
   nesk_txt
   band_out
