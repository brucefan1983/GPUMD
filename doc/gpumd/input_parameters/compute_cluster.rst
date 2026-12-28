.. _kw_compute_cluster:
.. index::
   single: compute_cluster (keyword in run.in)

``compute_cluster``
===================

Count connected clusters of selected atoms and optionally record their size distribution.

Syntax
------

::

  compute_cluster <interval> <rc> [min_size <M>] [histo <K>] [group <grouping_method> <group_id>] [types <sym_1> ...]

Parameters
----------

* ``interval`` is the number of MD steps between samples, from 1 to the run length.
* ``rc`` is a positive cutoff in Å.
  Atoms belong to the same cluster if connected by a chain of selected atoms with minimum-image distances :math:`r_{ij}\le r_c`.
  Each periodic box thickness must exceed :math:`2r_c`.
* ``min_size`` includes only clusters with at least :math:`M` atoms (default 1, minimum 1).
* ``histo`` adds :math:`K` size bins (1–1024), with the last bin including all larger clusters.
* ``group`` restricts the selection to the specified group.
* ``types`` selects the listed species at each sample, including species initially absent.
  With ``group``, both conditions must hold.

Output
------

:ref:`cluster.out <cluster_out>` gives the cluster count, size statistics and optional histogram.

Examples
--------

Track clusters of at least two V or Cr atoms every 50 steps, with a 10-bin histogram::

   compute_cluster 50 3.1 min_size 2 histo 10 types V Cr

Notes
-----

Each frame is analyzed independently.
Path-integral runs use bead 0.
