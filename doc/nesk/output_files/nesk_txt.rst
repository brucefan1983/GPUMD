.. _nesk_txt:
.. index::
   single: nesk.txt (NeSK model file)

``nesk.txt``
============

This text file contains the trained NeSK model and descriptor scalers.
Training writes it once at the end, using the final parameter values, including when the plateau scheduler stops training early.
It is read by :ref:`prediction mode <kw_nesk_prediction>`.

File format
-----------

The first line identifies the model format::

  nesk 2

The header then records the following information, in order:

* ``type`` and ``basis``: the element list and orbital basis.
* ``orbitals_per_atom`` and ``orbital_order``: the number and order of atomic orbitals.
* ``onsite_outputs``, ``homo_hopping_outputs``, and ``hetero_hopping_outputs``: the number and names of the onsite and Slater-Koster hopping channels.
* ``hetero_channel_order canonical_low_type_to_high_type``: the direction used to label heteronuclear channels, following the element order in ``type``.
* ``cutoff``, ``n_max``, ``basis_size``, ``l_max``, and ``neuron``: the descriptor, hopping-cutoff, and network settings.
* ``descriptor_parameterization ordered_center_neighbor_pairs``: descriptor coefficients indexed by the ordered central and neighbor element pair.
* ``hopping_pair_parameterization unordered_element_pairs``: hopping parameter blocks indexed by unordered element pairs.
* ``hopping_factorization env_ann_times_symmetric_pair_gn``: the factorized hopping construction described in :ref:`the model description <nesk_model>`.
* ``band_range``: the selected reference-band interval.
* One ``band_weight`` line per selected band.
* ``dispersion``: the dispersion weight and reciprocal-space width.

The parameter values and scalers follow the header in this form::

  parameters <number_of_parameters>
  <parameter_1>
  <parameter_2>
  ...
  q_scaler <number_of_descriptor_components>
  <scaler_1>
  <scaler_2>
  ...

Each value occupies one line.
The ``parameters`` block includes the trainable descriptor coefficients and network parameters.
The positive ``q_scaler`` values are determined from the training structures and reused for test and prediction data.

Using the model
---------------

Keep the matching :ref:`nesk.in <nesk_in>` with the model and set ``prediction 1`` to evaluate new structures and k-points.
The model header must agree with ``nesk.in`` in the element list and order, basis, descriptor and network settings, band range, band weights, and dispersion settings.
Training controls such as the epoch count and learning rate are not stored in this header.

The file stores the final model, rather than a model selected by the smallest test error.
It contains no AdamW moment estimates or training counters and is not a training restart file.
