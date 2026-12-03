.. _molecular_potential:

Fixed-topology molecular force field
************************************

The ``molecular`` potential combines Lennard-Jones (LJ) interactions and fixed
atomic charges with harmonic bonds, harmonic angles, periodic proper dihedrals
and harmonic improper dihedrals. In ``run.in``, supply the force-field file
followed by the topology file::

  potential forcefield.in topology.in

Use a cell that is periodic in all three directions. Each perpendicular cell
height must remain greater than twice the real-space cutoff :math:`r_c`.

Force-field file
================

The following ``forcefield.in`` gives the parameters for the four-site carbon
chain used below::

  molecular 1 C
  cutoff 9
  types 1
  0 C
  pairs 1
  0 0 3.5 0.00286203
  bond_types 1
  0 23.24316 1.529
  angle_types 1
  0 5.06059 112.7
  dihedral_types 1
  0 0.02819 3 0

Start the first line with ``molecular``, the number of chemical elements and
their symbols. Then give ``cutoff`` in angstroms, the ``types`` table and the
``pairs`` table, in that order. Each table header gives the number of records
that follow. Blank lines and whitespace-separated ``#`` comments are allowed
below the force-field header and throughout the topology file.

Each atom type maps to one element. Several types may share the same element.
For ``pairs``, supply one row ``type_i type_j sigma epsilon`` for each combination
with :math:`i\le j`, including the diagonal. Specify cross parameters explicitly.
Type IDs in each table run from zero to the number of types minus one.

After ``pairs``, the optional bonded parameter tables and the ``pppm`` record
may appear in any order. The bonded records correspond to the following
topology entries. All equilibrium angles and phases in the input are in degrees.

.. list-table::
   :header-rows: 1

   * - Force-field section
     - Parameter row
     - Topology section
     - Atom indices and type ID
   * - ``bond_types``
     - ``id k r0``
     - ``bonds``
     - ``A B id``
   * - ``angle_types``
     - ``id k theta0``
     - ``angles``
     - ``A B C id``
   * - ``dihedral_types``
     - ``id K n delta``
     - ``dihedrals``
     - ``A B C D id``
   * - ``improper_types``
     - ``id k chi0``
     - ``impropers``
     - ``I J K L id``

Topology file
=============

Begin ``topology.in`` with ``atoms`` and the number of atoms. Supply one row per
atom in ``model.xyz`` order, giving its force-field type ID and fixed charge in
units of the elementary charge. The element of the type must match the species
in ``model.xyz``. With :ref:`kw_replicate`, supply all atoms of the replicated
model in their expanded order. Any nonzero charge in ``model.xyz`` must agree
with the topology. ``dump_xyz charge`` and ``add_efield`` use the topology charges.

For the four-site chain, ``topology.in`` reads::

  atoms 4
  0 -0.10
  0  0.10
  0  0.10
  0 -0.10
  bonds 3
  0 1 0
  1 2 0
  2 3 0
  angles 2
  0 1 2 0
  1 2 3 0
  dihedrals 1
  0 1 2 3 0
  special_pairs 6
  0 1 0 0
  1 2 0 0
  2 3 0 0
  0 2 0 0
  1 3 0 0
  0 3 0.5 0.5

After the atom rows, ``bonds``, ``angles``, ``dihedrals``, ``impropers`` and
``special_pairs`` may appear in any order. Atom indices start at zero and
must be distinct within each record. List bonded terms, exclusions and scaled
pairs explicitly. Pairs absent from ``special_pairs`` use the ordinary
nonbonded interactions.
In this example, ``0 1 0 0`` excludes both LJ and primary-image Coulomb
interactions for atoms 0 and 1. The last row gives both interactions half
weight for atoms 0 and 3.

Nonbonded interactions
======================

**Lennard-Jones.** An ordinary pair contributes
:math:`4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]` for :math:`r<r_c` and zero
otherwise. The cutoff is unshifted. Give :math:`\sigma` in angstroms and
:math:`\epsilon` in eV. Set :math:`\epsilon=0` to disable LJ for a type pair.

**Electrostatics.** The periodic cell must be electrically neutral. If all
atomic charges are zero, GPUMD skips the Coulomb calculation. For charged
sites, GPUMD uses three-dimensional Ewald summation with conducting boundary
conditions, real-space cutoff :math:`r_c`, splitting parameter
:math:`\alpha=3.5/r_c` and Gaussian self-energy. The default solver evaluates
the reciprocal sum directly. To use particle-particle particle-mesh (PPPM),
add a record such as ``pppm 0.8`` after the LJ pair table. The value is the
target mesh spacing in angstroms, from 0.2 to 2.0 inclusive.

**Special pairs.** Each ``special_pairs`` row gives two distinct atom indices
and their LJ and Coulomb weights, in that order. List each unordered pair
once. Both weights range from zero to one. For a listed pair, the LJ weight
multiplies the full LJ potential at the selected periodic separation,
including beyond :math:`r_c`. The Coulomb weight likewise scales the
primary-image interaction at any separation. Other periodic images retain
their full Coulomb weight.

Bonded interactions
===================

For a periodic displacement, GPUMD subtracts the nearest integer from each
fractional component. A separation below half the smallest perpendicular cell
height guarantees an unambiguous image. This applies to special pairs, each
bond along a chain and each center-to-neighbor vector of an improper.

**Harmonic bond.** A bond A–B contributes :math:`\tfrac12 k(r-r_0)^2` at any
distance, including beyond :math:`r_c`. Give :math:`k\ge0` in eV/Å² and
:math:`r_0>0` in angstroms. List each bond once. Coincident endpoints have
bond energy :math:`\tfrac12 kr_0^2` and zero bond force and virial.

**Harmonic angle.** The middle atom B is the vertex of A–B–C. Both arms
B→A and B→C must have nonzero length. Reversing the endpoints gives the same
angle, so list it once. The energy is
:math:`\tfrac12 k_\theta(\theta-\theta_0)^2`, with the angular difference in
radians. Give :math:`k_\theta\ge0` in eV/rad² and :math:`0\le\theta_0\le180^\circ`.

**Periodic proper dihedral.** Each term on a chain A–B–C–D contributes
:math:`K[1+\cos(n\phi-\delta)]`, with :math:`K\ge0` in eV and positive integer
multiplicity :math:`n`. A–B–C and B–C–D must each define a plane. Project
B→A and C→D perpendicular to B→C. The signed angle :math:`\phi` runs from
the first projection to the second by the right-hand rule about B→C. Cis is
zero and trans is 180°. Reversing all four indices preserves :math:`\phi`.
To sum Fourier terms, repeat the quartet with a different type ID for each term.

**Harmonic improper dihedral.** The first atom I is the center. Select the
images of its neighbors J, K and L independently relative to I. In this
geometry, I–J–K and J–K–L must each define a plane. Project J→I and K→L
perpendicular to J→K. The signed angle :math:`\chi` runs from the first
projection to the second by the right-hand rule about J→K. Exchanging J and K
reverses its sign. List each ordered quartet and type once. For planar
formamide, number the carbonyl C, O, N and H bonded to C as 0, 1, 2 and 3.
The row ``0 1 2 3 0`` then selects improper type 0 with :math:`\chi=0`.

The energy is :math:`\tfrac12 k_\chi\Delta^2`. Give :math:`k_\chi\ge0` in
eV/rad² and :math:`-180^\circ\le\chi_0\le180^\circ`. Here :math:`\Delta` is
the shortest signed displacement from :math:`\chi_0` to :math:`\chi` in
radians. At :math:`|\Delta|=\pi`, GPUMD retains the energy and uses zero torque.

Per-atom energy and virial
==========================

For each bonded term, :math:`\mathbf F_i` denotes its force on atom :math:`i`
and :math:`\mathbf r_{Xi}` points from atom X to atom :math:`i` in the geometry
of that term. All nine components of the per-atom virial enter the heat-current
calculation.

* **Bond A–B.** Each endpoint receives half the energy and half the bond virial.
* **Angle A–B–C.** B receives the full energy. The virial on atom :math:`i` is
  :math:`\mathbf r_{Bi}\otimes\mathbf F_i`, so the vertex contribution is zero.
* **Proper A–B–C–D.** B and C each receive half the energy. The virial on atom
  :math:`i` is :math:`\tfrac12(\mathbf r_{Bi}+\mathbf r_{Ci})\otimes\mathbf F_i`,
  using the three consecutive bond vectors of the same unwrapped chain.
* **Improper I–J–K–L.** I receives the full energy. The virial on atom :math:`i`
  is :math:`\mathbf r_{Ii}\otimes\mathbf F_i`, so the center contribution is zero.
