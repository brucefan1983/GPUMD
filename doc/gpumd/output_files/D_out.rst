.. _D_out:
.. index::
   single: D.out (output file)

``D.out``
=========

For a dispersion, :ref:`compute_phonon <kw_compute_phonon>` writes one dynamical matrix for each point along the :ref:`path <kpoints_in>`.

File format
-----------

Let :math:`N` be the number of atoms before replication.
Each point occupies :math:`3N` rows with :math:`6N` columns.
The first :math:`3N` columns contain the real part of the matrix and the remaining :math:`3N` its imaginary part.
Both parts are in eV Å\ :sup:`-2` amu\ :sup:`-1`.
Rows and columns in each part follow :math:`x_0,y_0,z_0,x_1,y_1,z_1,\ldots`, with atoms numbered in ``model.xyz`` order.
The blocks follow the row order of :ref:`omega2.out <omega2_out>`.
