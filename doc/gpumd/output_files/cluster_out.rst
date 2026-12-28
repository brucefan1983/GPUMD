.. _cluster_out:
.. index::
   single: cluster.out (output file)

``cluster.out``
===============

:ref:`compute_cluster <kw_compute_cluster>` appends two ``#`` lines per run with the settings and column names.

File format
-----------

For each sampled step, let :math:`s` be the size in atoms of a cluster meeting ``min_size`` :math:`M`.
The sums :math:`S_1 = \sum s` and :math:`S_2 = \sum s^2` include only these clusters.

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
