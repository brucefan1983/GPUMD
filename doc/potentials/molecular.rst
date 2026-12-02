.. _molecular_potential:

Fixed-topology molecular force field
************************************

Use two files to assign Lennard-Jones (LJ) interactions, harmonic bonds, harmonic angles,
periodic proper dihedrals, harmonic improper dihedrals and fixed atomic charges to a fixed list of atoms::

  potential forcefield.in topology.in

The first file defines the force-field types and parameters. The second assigns
a type to each atom in the order of the coordinates in ``model.xyz``.
When using :ref:`kw_replicate`, supply the topology for all atoms in the
replicated model, in their expanded order.
Put the force-field header on the first line. Below it and in the topology,
blank lines and whitespace-separated ``#`` comments are allowed. Both files
are read at initialization. Use three periodic directions with each
perpendicular box height greater than twice the LJ cutoff throughout the run.

Force-field parameters
======================

A file for a single argon type reads::

  molecular 1 Ar
  cutoff 8.5
  types 1
  0 Ar
  pairs 1
  0 0 3.4 0.0103

The first line names the model, the number of chemical elements and their
symbols, as for an ordinary GPUMD potential file. The cutoff and
:math:`\sigma` are in angstroms and :math:`\epsilon` is in eV.
Each pair record contains the two force-field type IDs, :math:`\sigma`
and :math:`\epsilon`, in that order. The ordinary pair potential is
:math:`4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]` for :math:`r<r_c`
and zero for :math:`r\ge r_c`. The cutoff is unshifted.

Type IDs run from zero to the number of force-field types minus one.
Several types may share a chemical element. Supply one upper-triangular
pair record for each type combination, including the diagonal. Set
:math:`\epsilon=0` for a pair with no LJ interaction. Specify the final
cross parameters in the file. For example, two carbon types can have
independent interaction parameters::

  molecular 1 C
  cutoff 10
  types 2
  0 C
  1 C
  pairs 3
  0 0 3.5 0.003
  0 1 3.6 0.004
  1 1 3.8 0.005

Topology
========

For two argon atoms using the first force field, the topology reads::

  atoms 2
  0 0
  0 0

Each atom row gives its force-field type ID and charge in elementary charges.
The declared element of the type must match that atom's species in
``model.xyz``. The topology supplies the fixed charges. An optional nonzero XYZ
charge must agree with the topology at that atom. The topology charges are
available to ``dump_xyz charge`` and ``add_efield``.

For a neutral cell containing charged sites, GPUMD uses three-dimensional
Ewald summation with conducting boundary conditions. The real-space Coulomb
and LJ terms share the cutoff. The splitting parameter is
:math:`\alpha=3.5/r_c`. The energy includes the reciprocal sum and the
Gaussian self-energy. All-zero charges use only the short-range forces.

By default the reciprocal sum is evaluated directly. To use the particle-particle
particle-mesh (PPPM) solver, add one record after the LJ pair table in the
force-field file, for example::

  pppm 0.8

The number is the target mesh spacing in angstroms (0.2 to 2.0 inclusive).
Smaller spacings give finer meshes. Both solvers use the same real-space
cutoff, splitting parameter and special-pair weights.

Special pairs
=============

Append an optional ``special_pairs`` section after the atom rows.
List each unordered pair once using zero-based atom indices in XYZ order.
The last two fields give the LJ and Coulomb weights, both in the range
from zero to one. The Coulomb weight scales the primary-image interaction,
including beyond the real-space cutoff. Interactions with periodic replicas
retain their full Coulomb weight.

For example, these records exclude atoms 0 and 1 and scale the 0–3
interaction by one half in a topology with at least four atoms::

  special_pairs 2
  0 1 0.0 0.0
  0 3 0.5 0.5

A listed pair is removed from the ordinary cutoff calculation. A nonzero LJ
weight multiplies the full LJ potential at the pair's periodic displacement,
including beyond the ordinary cutoff. In a triclinic cell GPUMD wraps each
fractional displacement component to its nearest image. An intended 1–4
distance below half the smallest perpendicular box height guarantees
that this image stays unambiguous. Supply all desired
exclusions and scaled pairs explicitly.

Harmonic bonds
==============

To define a bond type, append a ``bond_types`` section after the LJ pair table
in the force-field file. For example::

  bond_types 1
  0 20.0 1.5

The columns are the bond type ID, force constant :math:`k` in
:math:`\mathrm{eV}/\text{Å}^2`, and equilibrium length :math:`r_0` in
angstroms. Bond type IDs run from zero to the number of bond types minus one.
Each bond contributes :math:`U = \tfrac12 k(r-r_0)^2`, with :math:`k \geq 0`
and :math:`r_0 > 0`.

In the topology file, list each bond once as two zero-based atom indices
followed by its bond type ID. The following example bonds atoms 0 and 1
and excludes their LJ interaction::

  bonds 1
  0 1 0
  special_pairs 1
  0 1 0.0 0.0

Both sections are optional and may appear in either order after the atom
rows. A bonded pair retains its ordinary LJ interaction unless explicitly
excluded or scaled by ``special_pairs``. Bonds are evaluated at every
distance, including beyond the LJ cutoff.

The bond vector uses the periodic image obtained by wrapping its fractional
displacement. Keep the bond shorter than half the smallest perpendicular
box height to ensure an unambiguous image. Each endpoint receives half of
the bond energy and half of the bond virial. If the endpoints coincide,
the bond contributes :math:`\tfrac12 k r_0^2` in total and zero force and
virial because the bond direction is undefined.

Harmonic angles
===============

After the LJ pair table in the force-field file, an optional ``angle_types``
section defines the bending parameters. It can precede or follow ``bond_types``.
For example::

  angle_types 1
  0 3.0 105.0

The columns give the zero-based angle type ID, force constant
:math:`k_\theta` in eV/rad², and equilibrium angle :math:`\theta_0` in
degrees. Supply each type ID from zero through the number of types minus
one exactly once. The potential is
:math:`U_\theta=\tfrac12 k_\theta(\theta-\theta_0)^2`, evaluated in
radians. The force constant must be nonnegative and the equilibrium angle
must lie between 0 and 180 degrees, inclusive.

List angles in the topology file after the atom rows. Each record gives three
atom indices and the angle type ID. **The middle atom is the vertex.** For
atoms in O, H, H order, the following record defines the H–O–H angle::

  angles 1
  1 0 2 0

The three atom indices must be distinct. Reversing the endpoints gives the
same angle, so supply it only once. The ``angles``, ``bonds`` and
``special_pairs`` sections may appear in any order. An angle can be used on
its own. Specify bond stretching and any desired 1–3 LJ exclusion separately.

For an angle A–B–C, GPUMD takes the periodic displacements from B to A and
from B to C independently. Keep each arm shorter than half the smallest
perpendicular box height for an unambiguous periodic image. With positive
stiffness each arm must have nonzero length.

The vertex B receives the entire angle energy and feels the force
:math:`\mathbf F_B=-\mathbf F_A-\mathbf F_C`. With this site-energy
assignment the endpoint virials contributed by this angle are
:math:`\mathbf r_{BA}\otimes\mathbf F_A` and
:math:`\mathbf r_{BC}\otimes\mathbf F_C`, respectively, and the
vertex virial contribution is zero. Here :math:`\mathbf r_{BA}` points
from B to A. GPUMD retains all nine per-atom virial components for the
heat current.

Periodic proper dihedrals
=========================

An optional force-field section lists the type ID, amplitude :math:`K\geq0` in
eV, positive integer multiplicity :math:`n`, and phase :math:`\delta` in
degrees. Each type ID from zero to the number of types minus one appears once.
For example::

  dihedral_types 2
  0 0.30 1 60
  1 0.12 3 180

The topology lists four distinct atom indices along the chain A–B–C–D,
followed by the type ID. These two records add two Fourier terms to the same
dihedral::

  dihedrals 2
  0 1 2 3 0
  0 1 2 3 1

Each term contributes :math:`K[1+\cos(n\phi-\delta)]`. The axis points from B
to C. Project the vectors from B to A and from C to D onto the plane
perpendicular to the axis. The signed angle from the first projection to
the second follows the right-hand rule about B–C. Thus cis is zero and
trans is 180 degrees. Reversing all four atom indices describes the same
dihedral. Supply a given quartet and type only once.

Each of the three consecutive bond vectors uses the same periodic image
convention as a harmonic bond. Keep each
bond shorter than half the smallest perpendicular box height to ensure an
unambiguous chain. If either plane is undefined (a zero bond or an exactly
collinear triplet), the term contributes zero energy, force and virial at
that geometry. A defined, nearly collinear dihedral can exert large forces.

Atoms B and C each receive half the term energy. For this assignment,
the virial on atom :math:`i` is
:math:`(\mathbf r_{Bi}+\mathbf r_{Ci})\otimes\mathbf F_i/2`,
where each displacement follows the same periodically unwrapped chain and
:math:`\mathbf F_i` is the force from this term. Define bond stretching,
angle bending and any 1–4 LJ or Coulomb scaling in their own sections.

Harmonic improper dihedrals
===========================

Use an improper dihedral to restrain four atoms toward a specified signed
angle. For example, the carbonyl carbon in formamide has three neighbors.
With the atom indices shown below, the planar configuration has
:math:`\chi=0`:

.. math::

   \begin{array}{ccccc}
       && \mathrm{O}(1) && \\
       && \Vert && \\
       && \mathrm{C}(0) && \\
       & / && \backslash & \\
       \mathrm{N}(2) &&&& \mathrm{H}(3)
   \end{array}

Append the type ID, force constant :math:`k_\chi\geq 0` in eV/rad² and
equilibrium angle :math:`\chi_0` in degrees (from −180 to 180 inclusive)
to the force-field file::

  improper_types 1
  0 3.0 0

In the topology, give four distinct atom indices and the improper type ID.
**The first atom I is the center.** The next three entries J, K and L give
its neighbors in the order used to define the angle. For the example above::

  impropers 1
  0 1 2 3 0

Take the periodic displacements from I to J, K and L independently, using
the same image convention as for bonds. In that geometry, project J→I and
K→L onto the plane perpendicular to J→K. The signed angle from the first
projection to the second follows the right-hand rule about J→K. Interchanging
J and K reverses the sign. List each ordered quartet and type once. Specify
bonds, angles and pair exclusions separately.

The energy is :math:`U=\tfrac12 k_\chi\Delta^2`, where :math:`\Delta` is the
shortest signed angular displacement from :math:`\chi_0` to :math:`\chi` in
radians. At exactly :math:`|\Delta|=\pi`, both rotation directions lower the
energy equally. GPUMD retains the energy and uses zero torque. If either
plane is undefined, the term contributes zero energy, force and virial.

Atom I receives the full term energy. The contribution to the virial on
each atom :math:`i` is :math:`\mathbf r_{Ii}\otimes\mathbf F_i`, where
:math:`\mathbf r_{Ii}` points from the center to the selected image of atom
:math:`i`, and :math:`\mathbf F_i` is its force from this improper. The
center's virial contribution is zero.
