.. _sw:
.. index::
   single: Stillinger-Weber potential

Stillinger-Weber potential
==========================

The implementation of the Stillinger-Weber (SW) potential in :program:`GPUMD` mimics the one in `LAMMPS <https://docs.lammps.org/pair_sw.html>`_ [Stillinger1985]_.
It supports an arbitrary number of atom types.

Potential form
--------------

Below we use :math:`i,j,k,\cdots` for atom indices and :math:`I,J,K,\cdots` for atom types.

The site potential can be written as

.. math::

   U_i = \frac{1}{2} \sum_{j \neq i} \phi_2(r_{ij}) + \frac{1}{2} \sum_{j \neq i} \sum_{k \neq i, j} \phi_3(r_{ij}, r_{ik}, \theta_{ijk}).

The two-body term :math:`\phi_2` takes the form

.. math::

   \phi_2(r_{ij}) = A_{IJ}\epsilon_{IJ} \left[ B_{IJ} \left(\frac{\sigma_{IJ}}{r_{ij}}\right)^{p_{IJ}} - \left(\frac{\sigma_{IJ}}{r_{ij}}\right)^{q_{IJ}} \right] \exp\left(\frac{\sigma_{IJ}}{r_{ij} - a_{IJ}\sigma_{IJ}}\right), \quad r_{ij} < a_{IJ}\sigma_{IJ},

and vanishes for :math:`r_{ij} \ge a_{IJ}\sigma_{IJ}`.

The three-body term :math:`\phi_3` (with atom :math:`i` as the center atom) takes the form

.. math::

   \phi_3(r_{ij}, r_{ik}, \theta_{ijk}) = \lambda_{IJK}\epsilon_{IJK} \left(\cos\theta_{ijk} - \cos\theta_{0,IJK}\right)^2 \exp\left(\frac{\gamma_{IJ}\sigma_{IJ}}{r_{ij} - a_{IJ}\sigma_{IJ}} + \frac{\gamma_{IK}\sigma_{IK}}{r_{ik} - a_{IK}\sigma_{IK}}\right),

for :math:`r_{ij} < a_{IJ}\sigma_{IJ}` and :math:`r_{ik} < a_{IK}\sigma_{IK}`, and vanishes otherwise.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Unit
   * - :math:`\epsilon`
     - eV
   * - :math:`\sigma`
     - Å
   * - :math:`a`
     - dimensionless
   * - :math:`\lambda`
     - dimensionless
   * - :math:`\gamma`
     - dimensionless
   * - :math:`\cos\theta_0`
     - dimensionless
   * - :math:`A`
     - dimensionless
   * - :math:`B`
     - dimensionless
   * - :math:`p`
     - dimensionless
   * - :math:`q`
     - dimensionless
   * - :math:`\mathrm{tol}`
     - dimensionless

File format
-----------

We have adopted the 14-column entry format used by `LAMMPS <https://docs.lammps.org/pair_sw.html>`_, prefixed with a single header line specifying ``sw``, the number of atom types, and the element symbols.
Blank lines, ``#`` comments, and multi-line entries are supported.

For a single-element system (e.g., silicon), the potential file reads::

  sw 1 Si
  Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0

For a two-element system (e.g., GaN), the potential file reads::

  sw 2 Ga N
  Ga Ga Ga 1.2000000 2.100 1.6 32.5 1.2 -0.333333333333 7.917 0.72 4.0 0.0 0.0
  N  N  N  1.2000000 1.300 1.8 32.5 1.2 -0.333333333333 7.917 0.72 4.0 0.0 0.0
  Ga Ga N  1.6136914 0.0   0.0 32.5 0.0 -0.333333333333 0.0   0.0  0.0 0.0 0.0
  Ga N  N  2.1700000 1.695 1.8 32.5 1.2 -0.333333333333 7.917 0.72 4.0 0.0 0.0
  N  Ga Ga 2.1700000 1.695 1.8 32.5 1.2 -0.333333333333 7.917 0.72 4.0 0.0 0.0
  N  Ga N  1.6136914 0.0   0.0 32.5 0.0 -0.333333333333 0.0   0.0  0.0 0.0 0.0
  N  N  Ga 1.6136914 0.0   0.0 32.5 0.0 -0.333333333333 0.0   0.0  0.0 0.0 0.0
  Ga N  Ga 1.6136914 0.0   0.0 32.5 0.0 -0.333333333333 0.0   0.0  0.0 0.0 0.0

Each 14-column entry follows the order::

  element_I element_J element_K epsilon sigma a lambda gamma costheta0 A B p q tol

The extension to more than two components is accordingly, requiring all :math:`N^3` combinations of the :math:`N` declared elements.

Notes on parameter conventions:

* For nonstandard species labels such as mW, atomic masses must be explicitly specified in model.xyz. For the mW water model, the mass of each particle should be 18.015 amu.
* Two-body parameters (:math:`\epsilon A`, :math:`B`, :math:`\sigma`, :math:`a\sigma`, :math:`p`, :math:`q`) and the three-body radial factor :math:`\gamma\sigma` for pair :math:`(I, J)` are taken from the ``I J J`` entry; three-body parameters (:math:`\epsilon\lambda` and :math:`\cos\theta_0`) for triplet :math:`(I, J, K)` are taken from the ``I J K`` entry.
* Entries are mapped by element symbol rather than row order, and entries containing elements not listed in the header line are ignored (allowing subsets of species to be used directly from multi-element LAMMPS ``.sw`` files).
* Two-body parameters between ``(I, J, J)`` and ``(J, I, I)`` and three-body parameters (:math:`\epsilon\lambda`, :math:`\cos\theta_0`) between ``(I, J, K)`` and ``(I, K, J)`` are checked for consistency within a tolerance of :math:`10^{-5}` (with symmetric three-body parameters averaged after passing the check).
* For any ``(I, J, J)`` pair participating in an active three-body interaction (:math:`\epsilon\lambda_{IJK} > 0`), :math:`\gamma > 0` is required.
* The ``tol`` parameter is read for file format compatibility but is not used in the calculations.
