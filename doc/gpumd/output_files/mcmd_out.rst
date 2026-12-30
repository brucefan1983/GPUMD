.. _mcmd_out:
.. index::
   single: mcmd.out (output file)

``mcmd.out``
============

Each :ref:`mc <kw_mc>` command appends two comment lines starting with ``#`` (command and column descriptions), then one row per MC call.

File format
-----------

Columns 1 and 2 give the MD step number and the overall trial acceptance ratio for that call.
The remaining columns depend on the mode.

* ``canonical`` has only these two columns.
* ``sgc`` and ``vcsgc`` add one concentration per listed species in input order.
  Divide each species count by the total number of atoms in the sampling group or, by default, the whole system.
  Unlisted species count in the denominator, so the sum can be less than one.
* ``gcmc`` gives the trial count in column 3.
  For each species in input order, the next three columns give its system-wide atom count after the trials and its insertion and deletion acceptance ratios.
  With ``overlap_cutoff``, each species block ends with the combined number of insertion and deletion trials rejected for overlap.

An acceptance ratio of zero is reported when no trials of that kind were attempted.
