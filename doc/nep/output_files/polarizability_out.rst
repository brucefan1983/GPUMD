.. _nep_polarizability_out:
.. index::
   single: polarizability_train.out (output file)
   single: polarizability_test.out (output file)

``polarizability_*.out``
========================

Each row gives 6 predicted polarizability components followed by 6 targets.
Both sets use the order ``xx yy zz xy yz zx``.

* :ref:`atomic_v 0 <kw_atomic_v>` (default) writes one row per structure. Predictions and targets are divided by the number of atoms. Missing targets in prediction mode are marked ``-1e6``.
* ``atomic_v 1`` writes direct atomic values, one row per atom in :ref:`input order <train_test_xyz>`.
