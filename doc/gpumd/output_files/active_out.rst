.. _active_out:
.. index::
   single: active.out (output file)

``active.out``
==============

Each :ref:`active <kw_active>` check appends a row, even below the selection threshold.

File format
-----------

The two columns give simulation time (fs) and force uncertainty :math:`\sigma_f` (eV/Å).
Nonfinite model forces give a NaN uncertainty.
