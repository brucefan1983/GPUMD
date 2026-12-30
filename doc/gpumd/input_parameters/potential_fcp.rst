.. _fcp:
.. index::
   single: Force constant potential

Force constant potential
========================

A force constant potential (FCP) [Brorsson2022]_ uses atomic displacements from a reference structure.
Pass the driver file to :ref:`potential <kw_potential>`.

File format
-----------

.. only:: html

   .. index:: !r0.in

The driver file has three lines.

::

   fcp <N> <symbols...>
   <highest_force_order> <highest_heat_current_order>
   <data_directory>

* ``highest_force_order`` (2 to 6) includes force constants from order 2 through the chosen order.
* Set ``highest_heat_current_order`` to ``2`` for the second-order heat current or ``3`` to include third-order terms.
  The latter requires third-order force constants.
* Give ``data_directory`` as a path without whitespace, either absolute or relative to the working directory.

In that directory, supply the following files.

* ``r0.in`` gives one reference position ``x y z`` in Å per atom, in :ref:`model.xyz <model_xyz>` order.
* ``fcs_order<n>.in`` and ``clusters_order<n>.in`` give the force constant tensors and associated atom clusters for each order ``n`` from 2 through ``highest_force_order``.

Examples
--------

For silicon, this ``fcp.txt`` uses orders 2–4 for forces and 2–3 for heat current.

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
