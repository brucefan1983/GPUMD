.. _fcp:
.. index::
   single: Force constant potential

Force constant potential
========================

A force constant potential (FCP) [Brorsson2021]_ uses atomic displacements from a reference structure.
Pass a driver file to :ref:`potential <kw_potential>` and prepare the reference positions and force constants in one directory.

File format
-----------

The driver file has three lines.

::

   fcp <N> <symbols...>
   <highest_force_order> <highest_heat_current_order>
   <data_directory>

* ``highest_force_order`` selects all force constants from order 2 through the specified order (2 to 6).
* ``highest_heat_current_order`` selects second-order terms (``2``) or second- and third-order terms (``3``) for the heat current.
  To include third-order terms, supply at least third-order force constants.
* ``data_directory`` is an absolute path or a path relative to the working directory.
  Use a path without whitespace.

The data directory must contain the following files.

* ``r0.in`` gives one reference position ``x y z`` in Å per atom, in :ref:`model.xyz <model_xyz>` order.
* ``fcs_order<n>.in`` and ``clusters_order<n>.in`` give the force constant tensors and associated atom clusters for each order ``n`` from 2 through ``highest_force_order``.

Examples
--------

For silicon with forces through fourth order and heat current through third order, write the following lines in ``fcp.txt``.

::

   fcp 1 Si
   4 3
   force_constants

Place ``r0.in`` and the three pairs of files for orders 2, 3 and 4 in ``force_constants/``.
Load the driver in ``run.in``.

::

   potential fcp.txt

Notes
-----

Use `hiphive <https://hiphive.materialsmodeling.org/moduleref/io.html#input-and-output>`_ [Eriksson2019]_ to generate the data files for the simulation cell.
Atom and tensor indices start at zero.
For fourth and higher orders, list the atom indices of each cluster in nondecreasing order.
