.. _mvac_out:
.. index::
   single: mvac.out (output file)

``mvac.out``
============

:ref:`compute_dos <kw_compute_dos>` appends one block of ``Nc`` rows per selection.
For group ID ``-1`` consecutive blocks follow ascending group ID from 0, without headers or separators.

File format
-----------

Column 1 gives correlation time in ps, starting at zero and increasing by the velocity sampling time.
Columns 2–4 give the dimensionless mass-weighted velocity autocorrelations along :math:`x,y,z`.
Each component is divided by its own zero-time value for the selected atoms.
