.. _cna_out:
.. index::
   single: cna.out (output file)

``cna.out``
===========

:ref:`compute_cna <kw_compute_cna>` appends two ``#`` lines per run with the analysis settings and column names.

File format
-----------

Each sampled step gives one integer row in this order::

   step OTHER FCC HCP BCC ICO

The ``diamond`` option appends ``CUBIC_DIAMOND`` and ``HEX_DIAMOND`` in columns 7 and 8.
Counts after the step number sum to the number of atoms in the selected group or the entire system.
