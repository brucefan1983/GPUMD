.. _mcmd_out:
.. index::
   single: mcmd.out (output file)

``mcmd.out``
============

This file records MC acceptance ratios and species concentrations.
It is generated when invoking the :ref:`mc keyword <kw_mc>`.

Results are appended to the file.

File format
-----------
The data in this file are organized as follows:

* column 1: number of :term:`MD` steps
* column 2: acceptance ratio of the :term:`MC` trials
* column 3 and more: species concentrations in the specified order

For ``mc sgc`` and ``mc vcsgc``, each concentration is the number of atoms of the corresponding species in the MC sampling region divided by the total number of atoms in that region.
The MC sampling region is the specified group if the ``group`` option is used, or the entire system otherwise.
Atoms of species not participating in MC trials are included in the denominator.
Therefore, the sum of the reported concentrations can be less than one.

For ``mc gcmc``, the columns are:

* column 1: number of :term:`MD` steps
* column 2: acceptance ratio of all the insertion and deletion trials of this call
* column 3: number of trials of this call, which is ``num_sweeps`` times the number of cells chosen in each sweep
* column 4 and more: for each species in the specified order, the number of atoms, the acceptance ratio of the insertions, and the acceptance ratio of the deletions;
  if ``overlap_cutoff`` is used, the number of insertions and deletions rejected by the overlap check is added after the deletion acceptance ratio of each species

An acceptance ratio is written as 0 when no trial of that kind was made.
