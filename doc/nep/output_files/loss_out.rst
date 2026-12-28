.. _loss_out:
.. index::
   single: loss.out (output file)

``loss.out``
============

Training appends a row every :ref:`output_interval <kw_output_interval>` generations.
Training RMSEs describe the current batch. Test RMSEs cover the entire test set and are zero without ``test.xyz``.
Of the two :ref:`structure weights <train_test_xyz>`, only ``energy_weight`` enters the reported energy RMSEs.
For predictions on the full training set, see the :doc:`prediction files <index>`.

File format
-----------

Each run, including a restart, appends a header before its rows::

  # format_version 1
  # output_interval 100
  # columns generation total L1 L2 rmse_energy_train ...

The first four columns give the generation, :ref:`total loss <nep_loss_function>` and the two regularization contributions.
Read ``# columns`` for the remaining fields.
For each quantity below, the file lists all ``rmse_<quantity>_train`` columns in the indicated order, then the corresponding ``rmse_<quantity>_test`` columns.

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - Model
     - Quantities
     - Units
   * - All energy models
     - ``energy``, ``force``, ``virial``
     - eV/atom, eV/Å, eV/atom
   * - Charge models
     - Then ``charge``, ``bec``
     - e/atom, e
   * - NEP-spin
     - Then ``mforce``, ``tau``
     - eV/muB, eV
   * - Dipole
     - ``dipole``
     - Input dipole units per atom
   * - Polarizability
     - ``polarizability``
     - Input polarizability units per atom

``charge`` measures the total-charge error divided by the number of atoms.
For tensor models, :ref:`atomic_v <kw_atomic_v>` selects global quantities divided by the atom count or direct atomic values.

NEP-spin reports Cartesian :ref:`magnetic force <kw_lambda_m>` and :ref:`torque <kw_lambda_tau>` for labeled atoms.
The :ref:`grouped response loss <kw_lambda_spin_response>` contributes to ``total`` only.
With :ref:`separate magnetic weights <kw_lambda_m_parallel>`, four more columns give unweighted RMSEs in eV/muB::

  rmse_m_parallel_train rmse_m_perp_train rmse_m_parallel_test rmse_m_perp_test

With :ref:`lambda_d <kw_lambda_d>`, the last two columns are ``rmse_ediff_train`` and ``rmse_ediff_test`` in eV.
Each uses the sum of weighted squared errors divided by the number of :ref:`combinations <ediff_in>` before taking the square root.
A batch or test set with no combinations gives zero.
