.. _msd_out:
.. index::
   single: msd.out (output file)

``msd.out``
===========

:ref:`compute_msd <kw_compute_msd>` appends one block per run.
Intermediate files use the same format.

File format
-----------

The ``#`` header records the command, format version, atom and group counts, group sizes, initial cell vectors, sampling time and column labels.
Each block contains ``Nc`` data rows.

* Column 1 gives correlation time in ps, starting at zero and increasing by the sampling time.
* Columns 2–4 give the MSD in Å² along :math:`x,y,z`.
* Columns 5–7 give the SDC in Å²/ps along :math:`x,y,z`.

With ``all_groups`` the six result columns repeat for each group in ascending order from group 0.
For :math:`M` groups there are :math:`1+6M` columns, including the shared time column.
