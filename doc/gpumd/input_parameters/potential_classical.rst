.. _potential_classical:
.. index::
   single: Lennard-Jones potential
   single: Tersoff potential (1988)
   single: Tersoff potential (1989)
   single: Stillinger-Weber potential

Lennard-Jones, Tersoff and Stillinger-Weber potentials
======================================================

Pass one parameter file to :ref:`potential <kw_potential>`.
Use the order of the :math:`N` symbols on the first line to number atom types from zero.

File format
-----------

.. _lennard_jones_potential:

Lennard-Jones
^^^^^^^^^^^^^

::

   lj <N> <symbols...>
   epsilon sigma cutoff

Supply :math:`N^2` rows for up to 10 atom types.
Vary the second index fastest, giving ``00 01 10 11`` for a binary system.
Give all cross terms explicitly, with identical parameters for ``ij`` and ``ji``.

Give the well depth ``epsilon`` in eV, the zero-crossing distance ``sigma`` in Å and the cutoff in Å.
Both energy and force can jump at the cutoff because GPUMD truncates the 12–6 potential without shifting it.

.. _tersoff_1988:

Tersoff (1988)
^^^^^^^^^^^^^^

::

   tersoff_1988 <N> <symbols...>
   A B lambda mu beta n c d h R S m alpha gamma

Supply :math:`N^3` rows of 14 numbers, one per ordered triplet ``I J K`` with ``I`` at the center [Tersoff1988]_.
Vary ``K`` fastest, then ``J``, then ``I``.
For two types the order is ``000 001 010 011 100 101 110 111``.

Give ``A`` and ``B`` in eV, ``lambda`` and ``mu`` in inverse Å, and the inner and outer cutoff radii ``R`` and ``S`` in Å.
Use ``m`` equal to 1 or 3 and give ``alpha`` in :math:`\text{\AA}^{-m}`.
The remaining parameters are dimensionless.

.. _tersoff_1989:

Tersoff (1989)
^^^^^^^^^^^^^^

::

   tersoff_1989 <N> <symbols...>
   A B lambda mu beta n c d h R S

Supply one row per element for one or two elements [Tersoff1989]_.
Use the same units as for :ref:`tersoff_1988`.
For two elements, append one line with the dimensionless mixing factor ``chi_01``.
The cross terms use geometric means for ``A``, ``B``, ``R`` and ``S`` and arithmetic means for ``lambda`` and ``mu``.
The factor ``chi_01`` multiplies the attractive cross term.

.. _sw:

Stillinger-Weber
^^^^^^^^^^^^^^^^

::

   sw <N> <symbols...>
   I J K epsilon sigma a lambda gamma costheta0 A B p q tol

After the header, use the 14-column `LAMMPS SW format <https://docs.lammps.org/pair_sw.html>`_ [Stillinger1985]_.
Identify each triplet by its element symbols, with ``I`` at the center.
Supply all :math:`N^3` triplets exactly once, in any order.
GPUMD skips entries involving other elements.
Entries can span lines and contain ``#`` comments.

* Give ``epsilon`` in eV and ``sigma`` in Å. All other parameters are dimensionless.
  Use the cosine of the equilibrium angle for ``costheta0``.
  Supply a nonnegative ``tol`` for file compatibility. It has no effect on the calculation.
* The ``I J J`` entry supplies the pair parameters, including the cutoff :math:`a\sigma`, and the three-body radial factor :math:`\gamma\sigma`.
  Match the pair parameters in ``I J J`` and ``J I I``.
  Use positive ``gamma`` for each pair in an active three-body term.
* Match :math:`\epsilon\lambda` and ``costheta0`` in ``I J K`` and ``I K J``.

Examples
--------

An argon parameter file with a 10 Å cutoff reads as follows.

::

   lj 1 Ar
   1.032e-2 3.405 10.0

A silicon SW parameter file reads as follows.

::

   sw 1 Si
   Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0

For binary Tersoff examples, see ``GaN_Nord_2003.txt`` (1988 format) and ``SiGe_Tersoff_1989.txt`` (1989 format) in ``potentials/tersoff/``.

Notes
-----

Follow the periodic cell size requirement in :ref:`model_xyz`.
For nonstandard species labels, specify the mass in ``model.xyz``.
For example, use 18.015 amu per particle for the ``mW`` water model.
