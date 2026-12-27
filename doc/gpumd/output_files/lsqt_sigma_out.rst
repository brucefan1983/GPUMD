.. _lsqt_sigma_out:
.. index::
   single: lsqt_sigma.out (output file)

``lsqt_sigma.out``
==================

:ref:`compute_lsqt <kw_compute_lsqt>` appends the running electrical conductivity :math:`\Sigma(E,t)` in S/m.

File format
-----------

Each MD step gives one row with the same energy grid as :ref:`lsqt_dos.out <lsqt_dos_out>`.
To reduce noise, average rows at the same correlation time across independent equilibrium runs.
