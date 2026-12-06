.. _cna_out:
.. index::
   single: cna.out (output file)

``cna.out``
===========

This file contains the per-step atom counts in each crystal structure class identified by Common Neighbor Analysis.
It is generated when invoking the :ref:`compute_cna keyword <kw_compute_cna>`.

File format
-----------

Without the :attr:`diamond` option, each sampled step writes 6 whitespace-separated integer columns:

* column 1: :term:`MD` step
* column 2: ``OTHER`` atom count
* column 3: ``FCC`` atom count
* column 4: ``HCP`` atom count
* column 5: ``BCC`` atom count
* column 6: ``ICO`` atom count

When the :attr:`diamond` option is enabled, two additional integer columns are appended:

* column 7: ``CUBIC_DIAMOND`` atom count
* column 8: ``HEX_DIAMOND`` atom count

At the start of each :ref:`run <kw_run>`, two ``#`` header lines are written:

.. code-block:: none

   # compute_cna <interval> adaptive rc_max <rc_max> [diamond] [group <grouping_method> <group_id>]
   # step OTHER FCC HCP BCC ICO [CUBIC_DIAMOND HEX_DIAMOND]

or, in fixed-cutoff mode:

.. code-block:: none

   # compute_cna <interval> cutoff <rc> [group <grouping_method> <group_id>]
   # step OTHER FCC HCP BCC ICO

The first header line records the sampling interval, mode, radial cutoff (in Å), and any active ``diamond`` or ``group`` options so the analysis settings for each run can be recovered from ``cna.out`` alone.
The second header line lists the column names in order.
The sum of structure counts in each row equals the total number of atoms (or the number of atoms in the selected :attr:`group`).
