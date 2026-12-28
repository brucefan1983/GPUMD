.. _ic_out:
.. index::
   single: ic.out (output file)

``ic.out``
===========

:ref:`compute_ic <kw_compute_ic>` appends ``Nc`` rows per run for the selected atom type.

File format
-----------

Column 1 gives correlation time in ps, starting at zero and increasing by the sampling time.
Columns 2–4 give the Nernst–Einstein ionic conductivities along :math:`x,y,z` in mS/cm.
