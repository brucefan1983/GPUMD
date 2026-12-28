.. _mforce_out_nep:
.. index::
   single: mforce_train.out (output file)
   single: mforce_test.out (output file)

``mforce_*.out``
=================

For each included atom, the first three columns give the predicted magnetic force in ``x y z`` order and the last three give the target, all in eV/muB.
Atoms excluded by :ref:`spin_type <kw_spin_type>` have zero predicted magnetic force.

* Training includes only structures with magnetic-force labels.
* :ref:`Prediction <kw_prediction>` includes every atom in ``train.xyz`` order. For unlabeled structures, exclude the three zero placeholders from error calculations.
