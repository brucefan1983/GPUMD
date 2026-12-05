.. _cluster_out:
.. index::
   single: cluster.out (output file)

``cluster.out``
===============

This file contains on-the-fly geometric cluster counts, atom-number moments, and optional size histograms.
It is generated when invoking the :ref:`compute_cluster keyword <kw_compute_cluster>`.

File format
-----------

At the start of each :ref:`run <kw_run>`, two ``#``-prefixed header lines are written.
The first records the cutoff and active command settings, and the second lists the column names.
Each sampled step appends one whitespace-separated row whose first 7 columns are:

* column 1: :term:`MD` step
* column 2: ``n_selected`` — total number of active atoms matching the selection criteria
* column 3: ``n_clusters`` — number of clusters with atom count :math:`s \ge M` (:attr:`min_size`)
* column 4: ``s_max`` — atom count of the largest cluster with :math:`s \ge M` (``0`` if ``n_clusters == 0``)
* column 5: ``s_num_avg`` — number-average cluster size :math:`S_n` in atoms
* column 6: ``s_wt_avg`` — weight-average cluster size :math:`S_w` in atoms
* column 7: ``s_wt_avg_excl_max`` — reduced weight-average cluster size :math:`S_w'` excluding one ``s_max`` cluster (``0`` when ``n_clusters <= 1``)

When :attr:`histo` :math:`K` is specified, :math:`K` additional integer columns are appended on the same line:

* columns :math:`8 \dots 7 + K - 1`: cluster counts for exact atom sizes :math:`s = M, M+1, \dots, M + K - 2`
* column :math:`7 + K`: cluster count for the tail bin :math:`s \ge M + K - 1`
