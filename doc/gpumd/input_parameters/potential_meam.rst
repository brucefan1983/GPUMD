.. _meam_potential:
.. index::
   single: Modified embedded-atom method

MEAM and 2NN-MEAM potentials
============================

Pass a single descriptor file to :ref:`potential <kw_potential>` for the modified embedded-atom method (MEAM) [Baskes1992]_ or its second-nearest-neighbor extension (2NN-MEAM) [Lee2000]_.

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

The fourth line is optional.
By default, GPUMD looks up each element symbol in the library.
To select different entries, supply one library name per element in header order.

Relative paths are resolved from the descriptor's directory.
Quote a path that starts with ``#`` or contains whitespace followed by ``#``, which otherwise starts a comment.

The parameter file uses indices starting at 1 in header order.
Set ``rc`` to change the radial cutoff from its default of 4 Å.
Set ``nn2(I,J) = 1`` to use 2NN-MEAM for pair ``I,J``.
A zero or omitted setting selects standard MEAM for that pair.

Examples
--------

For Ga and In at indices 1 and 2, respectively, use this descriptor in ``meam.txt``.

::

   meam 2 Ga In
   library.meam
   GaIn.meam

Load the descriptor in ``run.in``.

::

   potential meam.txt

If the library contains an entry named ``Ni4``, select it for Ni with default parameters as follows.

::

   meam 1 Ni
   library.meam
   NULL
   library_elements Ni4

Notes
-----

Atoms beyond the radial cutoff can contribute to screening.
In each periodic direction the perpendicular cell thickness must remain greater than
:math:`2.5(R_{\mathrm{screen}}+1\,\text{\AA})`, where :math:`R_{\mathrm{screen}}` is the screening radius determined by the potential parameters.
Use :ref:`replicate <kw_replicate>` to expand a smaller cell.
