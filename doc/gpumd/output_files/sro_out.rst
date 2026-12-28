.. _sro_out:
.. index::
   single: sro.out (output file)

``sro.out``
===========

:ref:`compute_sro <kw_compute_sro>` appends one row per shell at each sampled step.

File format
-----------

Each run starts with two header lines giving shell cutoffs in Å and column names::

   # cutoffs <rc_1> [<rc_2> ...]
   # step shell <A-A> <A-B> ...

The first two columns are the MD step and the shell index (starting at 1).
The remaining columns give Warren-Cowley parameters for ordered pairs in atom type order, including like pairs and types with no atoms.
Undefined values appear as ``nan``.
