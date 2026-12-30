.. _kw_import_q_scaler:
.. index::
   single: import_q_scaler (keyword in nep.in)

``import_q_scaler``
========================

Select the normalization factors for the descriptor components.

Syntax
------

::

  import_q_scaler <0 or 1>

Parameters
----------

For ordinary NEP training or restart without :ref:`fine_tune <kw_fine_tune>`, use either option.

* ``0`` (default) computes the factors from the current training structures at generation 0.
* ``1`` reads the factors from :ref:`nep.txt <nep_txt>`. Match the architecture and element order.
  This preserves the normalization when the training data change.

Output
------

None.

Examples
--------

::

  import_q_scaler 1

Notes
-----

Importing the scaler leaves the search state in :ref:`nep.restart <nep_restart>` unchanged.

.. _nep_spin_scaling:
.. _nep_spin_restart:

NEP-spin training and restart
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fresh NEP-spin training determines the scaler from ``train.xyz``, excluding response-only frames.
Structural components use the inverse range.
Each magnetic component :math:`q` is scaled by :math:`1/\max(1,\mathrm{RMS}(q),\max q-\min q)` without centering.

For a fresh run, ``import_q_scaler 1`` reads the scaler and :ref:`spin_type <kw_spin_type>` from ``nep.txt``.
The parameters are initialized anew and the energy reference is fitted to the current data.
On :ref:`restart <nep_restart>`, the matching ``nep.txt`` supplies the scaler even with ``import_q_scaler 0``.
``nep.restart`` supplies the search state and energy reference.
The model architecture and element order must match.
