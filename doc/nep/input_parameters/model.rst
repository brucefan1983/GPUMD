.. _nep_formalism:
.. _kw_model:
.. index::
   single: model (keyword in nep.in)

``model``
=============

This keyword selects the model for training or prediction.
The default is the NEP4 energy model [Song2024]_.
It maps each atom's local environment to a site energy using an element-specific neural network.

Syntax
------

::

  model <name>

Parameters
----------

Specify ``model`` at most once.
For prediction, match the ``model`` field in :ref:`nep.txt <nep_txt>`.

.. list-table::
   :header-rows: 1

   * - Name
     - Model
   * - ``nep``
     - Standard energy NEP (default)
   * - ``nep_dipole``
     - TNEP dipole
   * - ``nep_polarizability``
     - TNEP polarizability
   * - ``nep_temperature``
     - Temperature-dependent NEP
   * - ``nep_spin``
     - :ref:`Spin-dependent energy NEP <kw_spin_version>`
   * - ``qnep1``
     - Charge NEP with real-space, reciprocal-space and self-energy terms [Song2024b]_
   * - ``qnep2``
     - Charge NEP with reciprocal-space electrostatics [Cheng2025]_
   * - ``qnep3``
     - ``qnep2`` with charge self-energy correction [Fan2026]_
   * - ``nep_vdw``
     - NEP with learned long-range vdW
   * - ``qnep3_vdw``
     - ``qnep3`` with learned long-range vdW

See :ref:`train.xyz and test.xyz <train_test_xyz>` for the required labels.
For dipole and polarizability models, :ref:`atomic_v <kw_atomic_v>` selects global or atomic targets.

Output
------

None.

Examples
--------

::

  model nep

Notes
-----

Long-range models
^^^^^^^^^^^^^^^^^

The four charge models predict atomic charges and use the electrostatic terms listed above for periodic structures.
``nep_vdw`` and ``qnep3_vdw`` learn dispersion coefficients for the long-range :math:`r^{-6}` interaction.

Supply energy and force labels, with optional virial or stress labels.
For charge models, :ref:`lambda_q <kw_lambda_q>` and :ref:`lambda_z <kw_lambda_z>` weight the total-charge and Born-effective-charge errors, respectively.
Fitting Born effective charges assumes a common high-frequency dielectric constant across the dataset.
See :ref:`flip_charge <kw_flip_charge>` for restarting a charge model.

All five models support fully periodic and isolated structures in training and prediction. Isolated structures use direct summation.
The four charge models also support neutral slabs.
See :ref:`train.xyz and test.xyz <train_test_xyz>` for the cell and boundary conditions.
