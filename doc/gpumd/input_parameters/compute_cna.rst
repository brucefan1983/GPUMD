.. _kw_compute_cna:
.. index::
   single: compute_cna (keyword in run.in)

``compute_cna``
===============

Count atoms by local structure using common neighbor analysis (CNA).

Syntax
------

::

  compute_cna <interval> adaptive [rc_max <value>] [diamond] [group <grouping_method> <group_id>]
  compute_cna <interval> cutoff <rc> [group <grouping_method> <group_id>]

Parameters
----------

* ``interval`` gives the number of MD steps between samples, from 1 to the run length.
* ``adaptive`` sets a local bond cutoff from each atom's nearest-neighbor distances (Stukowski, 2012).
  ``rc_max`` is the search radius in Å (default 6).
  Include at least 12 neighbors for FCC, HCP or ICO and 14 for BCC.
  For BCC, choose a radius larger than the lattice constant.
* ``diamond`` adds a test for cubic and hexagonal diamond environments (Maras et al., 2016).
  The search must find four neighbors for the center atom and for each of its four nearest neighbors.
  The resulting second shell can extend beyond ``rc_max``.
* ``cutoff`` uses a fixed bond cutoff ``rc`` in Å (Faken & Jónsson, 1994).
* ``group`` counts only centers in the selected group.
  Atoms outside the group still contribute to coordination shells.

Each periodic box thickness must exceed twice the positive search radius (``rc_max`` or ``rc``).
Path-integral runs use bead 0.

.. _cna_out:

Output
------

.. index::
   single: cna.out (output file)

Each run appends two ``#`` lines with settings and column names to ``cna.out``, followed by one integer row per sampled step::

   step OTHER FCC HCP BCC ICO

The ``diamond`` option adds ``CUBIC_DIAMOND`` and ``HEX_DIAMOND`` in columns 7 and 8.
The counts sum to the number of atoms in the selected group or the entire system.

Examples
--------

Track diamond polytypes together with the other structures every 50 steps::

   compute_cna 50 adaptive diamond

Use a fixed cutoff for FCC Cu (:math:`a_0 = 3.615` Å, :math:`r_c \approx 0.854\,a_0`) and count centers in group 1 of grouping method 0::

   compute_cna 100 cutoff 3.09 group 0 1

Notes
-----

Each bond signature gives the number of common neighbors, the number of bonds among them and the number of bonds in their largest connected set.
The signatures for a center atom determine its class.

* ``FCC`` — 12 × (4, 2, 1)
* ``HCP`` — 6 × (4, 2, 1) and 6 × (4, 2, 2)
* ``ICO`` — 12 × (5, 5, 5)
* ``BCC`` — 8 × (6, 6, 6) and 6 × (4, 4, 4)
* ``OTHER`` — unmatched, including many surface and defect sites

With ``diamond``, GPUMD first checks whether all four nearest neighbors include the center among their own four nearest neighbors.
A complete 12-atom second shell with FCC or HCP signatures gives ``CUBIC_DIAMOND`` or ``HEX_DIAMOND``, respectively.
All remaining atoms undergo the usual adaptive test.
