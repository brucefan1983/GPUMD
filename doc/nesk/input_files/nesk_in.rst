.. _nesk_in:
.. index::
   single: nesk.in (input file)

``nesk.in``
===========

This file selects the NeSK model and controls training or prediction.
See :ref:`the model description <nesk_model>` for the relation between descriptors, Slater-Koster matrix elements, and electronic bands.

File format
-----------

Write one keyword per line::

  keyword parameter_1 parameter_2 ...

Blank lines are ignored, and ``#`` starts a comment extending to the end of the line.
Keyword names and element symbols are case-sensitive.
The :ref:`type <kw_nesk_type>` keyword is required and must occur once.
All other keywords have defaults.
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
  dispersion       0 inf
  batch            1 32
  epoch            100
  seed             2024
  learning_rate    0.001
  weight_decay     0

Apart from the required species list, these are the default values.
The :ref:`plateau scheduler <kw_nesk_lr_scheduler>` chooses its default patience from the number of updates per epoch when ``lr_scheduler`` is omitted.
With this band range, every training or test structure must supply at least six reference bands and contain enough atoms for at least six model eigenvalues.

To predict with a trained model, keep its model and band settings and add::

  prediction 1

Place :ref:`nesk.txt <nesk_txt>` in the same directory and provide the prediction structures and k-points in :ref:`train.xyz <nesk_train_test_xyz>`.
The model header is checked against ``nesk.in``, including the element order, basis, descriptor and network settings, band range, band weights, and dispersion settings.

The :ref:`keyword reference <nesk_input_parameters>` groups all settings by purpose.
