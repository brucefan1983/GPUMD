.. _energy_out:
.. index::
   single: energy_train.out (output file)
   single: energy_test.out (output file)

``energy_*.out``
================

Each row gives the predicted and target energies in eV/atom, in that order.
There is one row per structure in :ref:`train.xyz or test.xyz <train_test_xyz>` order, including when training uses multiple batches.
