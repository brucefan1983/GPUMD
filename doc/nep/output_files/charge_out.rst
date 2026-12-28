.. _charge_out:
.. index::
   single: charge_train.out (output file)
   single: charge_test.out (output file)

``charge_*.out``
================

Each row gives the predicted partial charge of one atom in units of :math:`e`.
These values are written before the uniform shift that enforces the specified total charge for electrostatics.
The single column follows :ref:`train.xyz or test.xyz <train_test_xyz>` order across all batches.
