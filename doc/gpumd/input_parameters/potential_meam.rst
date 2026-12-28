.. _meam_potential:
.. index::
   single: Modified embedded-atom method

MEAM and 2NN-MEAM potentials
============================

The modified embedded-atom method (MEAM) [Baskes1992]_ and its second-nearest-neighbor extension (2NN-MEAM) [Lee2000]_ use the same descriptor format.

File format
-----------

::

   meam <N> <symbols...>
   <library_file>
   <parameter_file_or_NULL>
   library_elements <entry_names...>

List 1 to 32 distinct elements in the header.
Supply the library and parameter files in `LAMMPS MEAM format <https://docs.lammps.org/pair_meam.html>`_ with energies in eV and lengths in Å.
Use ``NULL`` on the third line to apply the library defaults.

By default, GPUMD looks up each element symbol in the library.
To select other entries, give one name per element in header order on the optional fourth line.

Relative paths are resolved from the descriptor's directory.
Quote a path that starts with ``#`` or contains whitespace followed by ``#``, which otherwise starts a comment.

The parameter file uses indices starting at 1 in header order.
Set ``rc`` to change the radial cutoff from its default of 4 Å.
Set ``nn2(I,J) = 1`` to use 2NN-MEAM for pair ``I,J``.
A zero or omitted setting selects standard MEAM for that pair.

Examples
--------

This ``meam.txt`` assigns indices 1 and 2 to Ga and In, respectively.

::

   meam 2 Ga In
   library.meam
   GaIn.meam

Load the descriptor in ``run.in``.

::

   potential meam.txt

This descriptor uses the library entry ``Ni4`` for Ni with default parameters.

::

   meam 1 Ni
   library.meam
   NULL
   library_elements Ni4

Notes
-----

Screening can extend beyond the radial cutoff.
If a periodic cell is too small, GPUMD reports the required thickness.
Use :ref:`replicate <kw_replicate>` before ``potential`` to expand the cell.
