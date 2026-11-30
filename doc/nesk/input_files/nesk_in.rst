.. _nesk_in:
.. index::
   single: nesk.in (input file)

``nesk.in``
===========

This file defines the model and training controls in training mode, or selects calculation controls in prediction mode.
See :ref:`the model description <nesk_model>` for the relation between descriptors, Slater-Koster matrix elements, and electronic bands.

File format
-----------

Write one keyword per line::

  keyword parameter_1 parameter_2 ...

Blank lines are ignored, and ``#`` starts a comment extending to the end of the line.
Keyword names and element symbols are case-sensitive.
In training mode, the :ref:`type <kw_nesk_type>` keyword is required and must occur once.
All other training keywords have defaults.
Choose :ref:`band_range <kw_nesk_band_range>` to match the reference data and the number of orbitals in the model.

Example
-------

The following input explicitly lists common settings for a Si model::

  type             1 Si
  basis            sp3
  cutoff           5 4 5
  n_max            6 6
  basis_size       6 6
  l_max            4
  neuron           30 30
  band_range       0 6
  band_curriculum  1
  batch            1 32
  epoch            100
  seed             2024
  learning_rate    0.001
  weight_decay     0.005

Apart from the required species list, these are the default values.
The :ref:`plateau scheduler <kw_nesk_lr_scheduler>` chooses its default patience from the number of updates per epoch when ``lr_scheduler`` is omitted.
With this band range, every training or test structure must supply at least six reference bands and contain enough atoms for at least six model eigenvalues.

To predict with a trained model, the entire input can be::

  prediction 1

Place :ref:`nesk.txt <nesk_txt>` in the same directory and provide the prediction structures and k-points in :ref:`train.xyz <nesk_train_test_xyz>`.
The model architecture is read entirely from ``nesk.txt``.
Only ``prediction``, ``batch``, ``band_range``, and ``band_weight`` are accepted in prediction mode.
See :ref:`prediction <kw_nesk_prediction>` for the default band selection.

The :ref:`keyword reference <nesk_input_parameters>` groups all settings by purpose.
