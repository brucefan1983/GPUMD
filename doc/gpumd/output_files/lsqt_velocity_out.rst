.. _lsqt_velocity_out:
.. index::
   single: lsqt_velocity.out (output file)

``lsqt_velocity.out``
=====================

:ref:`compute_lsqt <kw_compute_lsqt>` appends root-mean-square electron velocities in m/s along the selected direction.

File format
-----------

Each MD step gives one row with the same energy grid as :ref:`lsqt_dos.out <lsqt_dos_out>`.
Average over equilibrium samples and exclude energies in band gaps, where the estimates are unreliable.
