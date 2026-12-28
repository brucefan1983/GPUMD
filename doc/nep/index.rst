.. _nep_executable:
.. index::
   single: nep executable

nep executable
**************

The ``nep`` executable trains NEP models [Fan2021]_ [Fan2022a]_ [Fan2022b]_ and evaluates existing models against reference data.

1. Prepare :ref:`train.xyz <train_test_xyz>` and, optionally, ``test.xyz`` for independent testing.
2. Select the species, model and training settings in :ref:`nep.in <nep_in>`.
3. Run ``nep`` in the input directory.
4. Check :ref:`loss.out <loss_out>` and the :doc:`prediction files <output_files/index>`. Training saves the model in :ref:`nep.txt <nep_txt>`.

See :ref:`nep.restart <nep_restart>` to resume training, :ref:`fine_tune <kw_fine_tune>` to adapt a foundation model or :ref:`prediction <kw_prediction>` to evaluate an existing model.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   input_files/index
   input_parameters/index
   output_files/index
