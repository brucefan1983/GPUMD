.. _nesk_executable:
.. index::
   single: nesk executable

nesk executable
***************

The ``nesk`` executable trains Neural Slater-Koster (NeSK) tight-binding models and predicts electronic bands.
NeSK uses NEP descriptors of atomic environments to learn onsite energies and hopping integrals in a Slater-Koster Hamiltonian.
See the :ref:`model description <nesk_model>` for the basis, Hamiltonian, and training objective.

For training:

1. Prepare :ref:`train.xyz <nesk_train_test_xyz>` with atomic structures, k points, and reference band energies.
   Provide ``test.xyz`` to monitor errors on a separate test set.
2. Write :ref:`nesk.in <nesk_in>` to specify the chemical species, orbital basis, and training settings.
   The :ref:`keyword reference <nesk_input_parameters>` groups the settings by purpose.
3. Run ``nesk`` in the directory containing the input files.
4. Inspect :ref:`loss.out <nesk_loss_out>` and :ref:`band_train.out <nesk_band_out>` to assess the model.
   With a test set, ``band_test.out`` contains the test predictions.
   The trained model is written to :ref:`nesk.txt <nesk_txt>`.

To predict with an existing model, write :ref:`prediction 1 <kw_nesk_prediction>` in ``nesk.in`` and provide ``nesk.txt``. The model architecture is read from ``nesk.txt``.
The structures and k points to evaluate are read from ``train.xyz``; reference band energies are optional in this mode.
Run ``nesk`` from that directory and read the predictions in ``band_train.out``.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   model
   input_files/index
   input_parameters/index
   output_files/index
