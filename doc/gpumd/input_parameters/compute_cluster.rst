.. _kw_compute_cluster:
.. index::
   single: compute_cluster (keyword in run.in)

``compute_cluster``
===================

This keyword identifies geometric clusters (connected components) among selected atoms on the fly using a distance cutoff and writes summary size statistics and an optional cluster-size histogram.
It works for both classical :term:`MD` (including hybrid :term:`MC`/:term:`MD`) and :term:`PIMD`.

Syntax
------

This keyword is used as follows::

  compute_cluster <interval> <rc> [min_size <M>] [histo <K>] [group <grouping_method> <group_id>] [types <sym_1> ...]

Parameters
----------

* :attr:`interval` is the sampling interval in :term:`MD` steps. It must be a positive integer not exceeding the number of steps in the current :ref:`run <kw_run>`.
* :attr:`rc` is the distance cutoff (in Ångstrom, :math:`r_c > 0`). Two selected atoms belong to the same cluster if they are connected directly or indirectly by pairs satisfying :math:`r_{ij} \le r_c` under the minimum-image convention. In every periodic direction, the simulation box thickness must be greater than :math:`2\,r_c` (small boxes with thickness :math:`\le 2\,r_c` are rejected).
* :attr:`min_size` *(optional)* sets the minimum cluster atom count :math:`M \ge 1` (default ``1``) included in the reported cluster count, size moments, and histogram.
* :attr:`histo` *(optional)* appends :math:`K` (:math:`1 \le K \le 1024`) cluster-count histogram columns covering sizes :math:`M, M+1, \dots, M+K-2` and an overflow tail bin :math:`s \ge M+K-1`.
* :attr:`group` *(optional)* restricts the active atom set to :attr:`group_id` of :attr:`grouping_method`.
* :attr:`types` *(optional)* restricts the active atom set to one or more chemical species symbols (evaluated dynamically from current atom types at each sampled step, supporting :ref:`mc <kw_mc>` runs). Symbols must belong to the runtime type mapping, and may refer to a type with no atoms in the initial structure. When both :attr:`group` and :attr:`types` are given, their intersection is used.

Specify ``compute_cluster`` before each :ref:`run <kw_run>` that should produce output.
For path-integral runs (:term:`PIMD`, :term:`RPMD`, and :term:`TRPMD`), the calculation uses the positions of bead 0, following :ref:`compute_rdf <kw_compute_rdf>`.

Output
------

The cluster statistics are written to the :ref:`cluster.out <cluster_out>` file.

Examples
--------

Example 1: Compute cluster statistics for all atoms every 100 steps with a cutoff of 3.2 Å::

   compute_cluster 100 3.2

Example 2: Track multi-atom solute clusters (:math:`s \ge 2`) of ``V`` and ``Cr`` every 50 steps with a 10-bin size histogram::

   compute_cluster 50 3.1 min_size 2 histo 10 types V Cr

Notes
-----

Let :math:`\mathcal{C}` denote the set of connected components among the selected atoms whose atom counts satisfy :math:`s_c = |C| \ge M`, with :math:`N_{\mathrm{clust}} = |\mathcal{C}|`, :math:`S_1 = \sum_{C \in \mathcal{C}} s_c`, :math:`S_2 = \sum_{C \in \mathcal{C}} s_c^2`, and :math:`S_{\max} = \max_{C \in \mathcal{C}} s_c` (or ``0`` when :math:`N_{\mathrm{clust}} = 0`). The reported mean sizes are:

* Number-average cluster size: :math:`S_n = S_1 / N_{\mathrm{clust}}` (``0`` if :math:`N_{\mathrm{clust}} = 0`);
* Weight-average cluster size: :math:`S_w = S_2 / S_1` (``0`` if :math:`S_1 = 0`);
* Reduced weight-average cluster size excluding a single largest cluster: :math:`S_w' = (S_2 - S_{\max}^2) / (S_1 - S_{\max})` (``0`` if :math:`S_1 \le S_{\max}`).

All cluster sizes are reported in atom counts (not geometric radii), and cluster identification is performed independently at each sampled frame without persistent cross-frame cluster IDs or periodic spanning-loop topology indices.
