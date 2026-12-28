.. _potential_eam:
.. index::
   single: Embedded atom method
   single: Angular-dependent potential

EAM and ADP potentials
======================

Use analytical parameters or tables for the embedded atom method (EAM) and tables for the angular-dependent potential (ADP).

File format
-----------

.. _eam:

Analytical EAM
^^^^^^^^^^^^^^

For the Zhou model [Zhou2004]_, give 21 parameters per element in header order (up to 18 elements).

::

   eam_zhou_2004 <N> <symbols...>
   r_e f_e rho_e rho_s alpha beta A B kappa lambda
   F_n0 F_n1 F_n2 F_n3 F_0 F_1 F_2 F_3 eta F_e cutoff

The two lines below the header form one set.
Use the units of Table III in [Zhou2004]_, with ``r_e`` and ``cutoff`` in Å and energies in eV.
GPUMD uses the largest cutoff for all elements.

For the single-element Dai model [Dai2006]_, supply nine parameters.

::

   eam_dai_2006 1 <symbol>
   A d c c_0 c_1 c_2 c_3 c_4 B

The density and pair cutoffs are ``d`` and ``c`` in Å.
Use eV/Å for ``A``, inverse Å for ``B`` and :math:`\mathrm{eV}/\text{\AA}^{n+2}` for :math:`c_n`.

.. _adp:

Tabulated EAM and ADP
^^^^^^^^^^^^^^^^^^^^^

Use a LAMMPS `eam/alloy <https://docs.lammps.org/pair_eam.html>`_ or `ADP <https://docs.lammps.org/pair_adp.html>`__ file [Mishin2005]_.
Replace the first comment line with the corresponding model name followed by the element count and symbols copied from line 4.
Keep the order of the symbols and leave all other lines unchanged.

* EAM alloy file with ``2 Cu Ni`` on line 4 — use ``eam/alloy 2 Cu Ni`` on line 1.
* ADP file with ``2 Cu Ta`` on line 4 — use ``adp 2 Cu Ta`` on line 1.

Examples
--------

Copy ``CuNi.eam.alloy`` from ``potentials/eam/`` to the working directory and load it in ``run.in``.

::

   potential CuNi.eam.alloy

For ADP, copy the Cu–Ta [Pun2015]_ or U–Mo [Starikov2018]_ table from ``potentials/adp/``.
The following command loads the Cu–Ta table.

::

   potential CuTa_LJ15_2014.adp.txt

Notes
-----

Follow the periodic cell size requirement in :ref:`model_xyz`.
