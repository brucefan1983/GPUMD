.. _lsqt_dos_out:
.. index::
   single: lsqt_dos.out (output file)

``lsqt_dos.out``
================

:ref:`compute_lsqt <kw_compute_lsqt>` appends the electronic density of states in states per atom per eV.

File format
-----------

Each MD step gives one row with ``num_energies`` columns in increasing energy order from ``E_1`` to ``E_2``.
Average over equilibrium samples.
