.. _nesk_txt:
.. index::
   single: nesk.txt (NeSK model file)

``nesk.txt``
============

This text file contains the complete trained NeSK model, including its architecture, parameters, descriptor scalers, and a global energy shift.
Training writes it once at the end, including when the plateau scheduler stops training early.
In :ref:`prediction mode <kw_nesk_prediction>`, the model architecture is read from this file rather than from ``nesk.in``.

File format
-----------

NeSK model files use ``format_version 1``. For example, the header of a SiGe model can be::

  nesk 2 Si Ge
  format_version 1
  basis sp3d5sstar
  cutoff 5 4 5
  n_max 6 6
  basis_size 6 6
  l_max 4
  neuron 30 30
  energy_shift -0.0681506381
  @ parameters 7083
  ...
  @ q_scaler 35
  ...

See the `NeSK model format specification <https://github.com/brucefan1983/GPUMD/blob/master/potentials/nesk/nesk_model_format.md>`_ for the complete syntax and parameter layout.

The ``energy_shift`` is one constant in eV determined from the final training-set predictions. It is added to all eigenvalues and is independent of structure and k-point.
The parameter vector contains only the trainable model parameters.

The model file does not contain band-selection or training controls, optimizer state, or training counters.
It stores the final model rather than a model selected by the smallest test error.
