.. _dxa_out:
.. index::
   single: dxa.out (output file)

``dxa.out``
===========

:ref:`compute_dxa <kw_compute_dxa>` appends a tab-separated row for each
Burgers-vector family per sampling step. Each group includes ``Other`` (ID 0)
and all catalogued families for the reference lattice, including families with
zero detected segments. An observed family from a different local lattice
also has its own row.

``step`` counts from 1 in each run. ``volume_A3`` is the absolute cell volume in
cubic angstroms. ``total_length_A``, ``total_segments``, and ``density_m-2`` are
whole-frame values repeated on each family row. The dislocation density is
the total line length divided by the cell volume and converted to inverse
square metres. ``family_id`` and ``family`` identify the family.
``family_length_A`` is its line length in angstroms and ``family_segments``
is its number of segments.

The remaining fields record the reference lattice, circuit and line-processing
parameters, periodicity on each axis (1 for periodic), and the backend
identifier ``cuda_dxa``. Floating-point output uses 17 significant digits.
