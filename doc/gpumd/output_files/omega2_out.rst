.. _omega2_out:
.. index::
   single: omega2.out (output file)

``omega2.out``
==============

This file contains the squared angular frequencies :math:`\omega^2(\boldsymbol{k})` at different :math:`\boldsymbol{k}`-points.

File format
-----------

The first line begins with ``#`` and lists the cumulative path coordinates of the high-symmetry points, followed by their labels.
Labels for separate paths are separated by ``|``.

Each data row corresponds to one point along the :ref:`path <kpoints_in>`:

* Column 1 gives the cumulative path length in Å\ :sup:`-1`.
* The remaining :math:`3N` columns give the squared angular frequencies in ps\ :sup:`-2` in ascending order, where :math:`N` is the number of atoms before replication.

To obtain the ordinary frequency in THz for a nonnegative eigenvalue, use :math:`\nu = \sqrt{\omega^2}/(2\pi)`.
A negative value of :math:`\omega^2` corresponds to an imaginary frequency, with magnitude :math:`\sqrt{-\omega^2}/(2\pi)` in THz.
