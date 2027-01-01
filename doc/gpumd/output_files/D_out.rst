``D.out`` and ``omega2.out``
============================

For a dispersion, :ref:`compute_phonon <kw_compute_phonon>` writes both files in the order of the points along the :ref:`path <kpoints_in>`.
Let :math:`N` be the number of atoms before replication.

.. _D_out:

``D.out``
---------

.. index::
   single: D.out (output file)

Each point has one dynamical matrix with :math:`3N` rows and :math:`6N` columns.
The first :math:`3N` columns contain the real part of the matrix and the remaining :math:`3N` its imaginary part.
Both parts are in eV Å\ :sup:`-2` amu\ :sup:`-1`.
Rows and columns in each part follow :math:`x_0,y_0,z_0,x_1,y_1,z_1,\ldots`, with atoms numbered in ``model.xyz`` order.

.. _omega2_out:

``omega2.out``
--------------

.. index::
   single: omega2.out (output file)

The first line begins with ``#`` and lists the cumulative path coordinates of the high-symmetry points, followed by their labels.
Labels for separate paths are separated by ``|``.

Each data row corresponds to one point on the path.

* Column 1 gives the cumulative path length in Å\ :sup:`-1`.
* The remaining :math:`3N` columns give the squared angular frequencies in ps\ :sup:`-2` in ascending order.

To obtain the ordinary frequency in THz for a nonnegative eigenvalue, use :math:`\nu = \sqrt{\omega^2}/(2\pi)`.
A negative value of :math:`\omega^2` corresponds to an imaginary frequency, with magnitude :math:`\sqrt{-\omega^2}/(2\pi)` in THz.
