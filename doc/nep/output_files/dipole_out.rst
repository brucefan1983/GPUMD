.. _nep_dipole_out:
.. index::
   single: dipole_train.out (output file)
   single: dipole_test.out (output file)

``dipole_*.out``
================

Each row gives 3 predicted dipole components followed by 3 targets.
Both sets use the order ``x y z``.

* :ref:`atomic_v 0 <kw_atomic_v>` (default) writes one row per structure. Predictions and targets are divided by the number of atoms. Missing targets in prediction mode are marked ``-1e6``.
* ``atomic_v 1`` writes direct atomic values, one row per atom in :ref:`input order <train_test_xyz>`.
