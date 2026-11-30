.. _nesk_txt:
.. index::
   single: nesk.txt (NeSK model file)

``nesk.txt``
============

This file contains the complete trained NeSK model and is written at the end of training.
It contains the model architecture, parameters, descriptor scalers, and a global energy shift required for :ref:`prediction <kw_nesk_prediction>`.
The energy shift, in eV, is determined from the final training-set predictions and added to all predicted eigenvalues.
The final model is saved regardless of the test-set error.
