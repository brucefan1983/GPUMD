.. _kw_lambda_d:
.. index::
   single: lambda_d (keyword in nep.in)

``lambda_d``
================

Weight differences and other linear combinations of total energies in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_d <weight>

Parameters
----------

Give a positive weight to enable this term for energy-model training.
Label the participating structures with ``name`` in :ref:`train.xyz <train_test_xyz>` and supply :ref:`ediff.in <ediff_in>` with at least one complete training combination.

For the :math:`N_\mathrm{comb}` combinations in a batch, the loss contribution is

.. math::

   \lambda_d \sqrt{\frac{1}{N_\mathrm{comb}} \sum_k w_k
   \left[ \sum_i c_{ki} \left( E_i - E_i^\mathrm{tar} \right) \right]^2}.

Here :math:`E_i` and :math:`E_i^\mathrm{tar}` are predicted and target total energies in eV,
:math:`c_{ki}` is the coefficient of structure :math:`i` and :math:`w_k` is the combination weight.
Balancing the element counts cancels element-specific energy offsets.
Structure weights ``weight`` and ``energy_weight`` do not affect this term.

Omit ``lambda_d`` to ignore ``ediff.in``.
Prediction with energy models ignores this term.
Dipole and polarizability models reject the keyword in either mode.

Output
------

When the term is active, :ref:`loss.out <loss_out>` has two additional columns, ``rmse_ediff_train`` and ``rmse_ediff_test``.

Examples
--------

::

  lambda_d 1.0

Notes
-----

Structures linked by training combinations stay in one batch.
This can change batch membership for other structures too.
If a group exceeds :ref:`batch <kw_batch>`, ``nep`` reports the largest actual batch size.
Empty batches are dropped.
