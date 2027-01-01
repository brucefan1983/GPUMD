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

.. _cluster_out:

Output
------

.. index::
   single: cluster.out (output file)

Each run appends two ``#`` lines with settings and column names to ``cluster.out``, followed by one row per sampled step.
Let :math:`M` be ``min_size`` and :math:`s` the size of a cluster in atoms.
The sums :math:`S_1 = \sum s` and :math:`S_2 = \sum s^2` include only clusters with :math:`s\ge M`.

#. MD step.
#. ``n_selected`` — atoms selected before applying ``min_size``.
#. ``n_clusters`` — number :math:`n` of qualifying clusters.
#. ``s_max`` — largest qualifying size :math:`s_{\max}`.
#. ``s_num_avg`` — number average :math:`S_1/n`.
#. ``s_wt_avg`` — weight average :math:`S_2/S_1`.
#. ``s_wt_avg_excl_max`` — weight average excluding one largest cluster, :math:`(S_2-s_{\max}^2)/(S_1-s_{\max})`.

Empty sets give zero for the maximum and averages.
With ``histo`` :math:`K`, the next :math:`K-1` columns count clusters of sizes :math:`M,\ldots,M+K-2`.
The last column counts all clusters of size :math:`s\ge M+K-1`.

Examples
--------

Track clusters of at least two V or Cr atoms every 50 steps, with a 10-bin histogram::

   compute_cluster 50 3.1 min_size 2 histo 10 types V Cr

Notes
-----

Each frame is analyzed independently.
Path-integral runs use bead 0.
