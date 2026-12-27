.. _kw_import_q_scaler:
.. index::
   single: import_q_scaler (keyword in nep.in)

``import_q_scaler``
========================

For ordinary structural NEP, when training or resuming without ``fine_tune``, :program:`nep` computes ``q_scaler``, the per-descriptor-component normalization used by the neural network, from the training structures of the current run at generation 0.
This keyword instead tells :program:`nep` to read ``q_scaler`` from the ``nep.txt`` file present in the run directory, skipping that computation.
This naturally requires such a file to be present.

Syntax
------

::

  import_q_scaler <0 or 1>

Parameters
----------

The flag is 0 (default) or 1. A value of 1 imports the descriptor normalization from ``nep.txt``.

Output
------

None.

Examples
--------

::

  import_q_scaler 1

Notes
-----

Use this option to retain a model's descriptor normalization when continuing training on different data.
Provide ``nep.txt`` with exactly the same architecture and species as the current run.
This option does not extract species or change the search state read from ``nep.restart``.
For extraction from a foundation model, see :ref:`fine_tune <kw_fine_tune>`.

.. _nep_spin_scaling:
.. _nep_spin_restart:

NEP-spin training and restart
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fresh NEP-spin training determines the scaler from ``train.xyz``, excluding response-only frames.
Structural components use the inverse range.
Each magnetic component :math:`q` is scaled by :math:`1/\max(1,\mathrm{RMS}(q),\max q-\min q)` without centering.

For a fresh run, ``import_q_scaler 1`` loads only the scaler.
The parameters are initialized anew and the energy reference is fitted to the current data.
On :ref:`restart <nep_restart>`, the matching ``nep.txt`` supplies the scaler even with ``import_q_scaler 0``.
``nep.restart`` supplies the search state and energy reference.
The model architecture and element order must match.
NEP-spin does not support ``fine_tune``.
