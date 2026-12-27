.. _virial_out:
.. index::
   single: virial_train.out (output file)
   single: virial_test.out (output file)

``virial_*.out``
================

Each row gives the predicted virial components followed by the target components in eV/atom for one :ref:`structure <train_test_xyz>`.

* Ordinary energy models use 12 columns, with each tensor ordered ``xx yy zz xy yz zx``.
* NEP-spin uses 18 columns, with each full tensor ordered ``xx xy xz yx yy yz zx zy zz``.

Missing target components are marked ``-1e6``.
See :ref:`stress_*.out <stress_out>` for the symmetric stress in GPa.
