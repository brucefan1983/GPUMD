.. _stress_out:
.. index::
   single: stress_train.out (output file)
   single: stress_test.out (output file)

``stress_*.out``
================

Each row gives six predicted and six target stress components in GPa for one structure.
Both sets use the order ``xx yy zz xy yz zx``.
Missing targets are marked ``-1e6``.

For cell virial :math:`W` and volume :math:`V`, the output uses :math:`W/V`, positive in compression and without kinetic contributions.
The input ``stress`` in :ref:`train.xyz or test.xyz <train_test_xyz>` uses :math:`-W/V` in eV/Å³.
For NEP-spin the stress output uses :math:`(W+W^\mathrm{T})/(2V)`, while :ref:`virial_*.out <virial_out>` retains all nine components.
