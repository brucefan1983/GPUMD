.. _molecular_potential:
.. index::
   single: Fixed-topology molecular force field

Fixed-topology molecular force field
====================================

Use the ``molecular`` model for Lennard-Jones (LJ) interactions, fixed charges and explicit bonded interactions.
Pass the force-field file first and the topology file second to :ref:`potential <kw_potential>`.

File format
-----------

Start each table with its name and number of records.
Number atoms from zero in ``model.xyz`` order.
Use consecutive type IDs starting at zero in each table.
Blank lines and whitespace-separated ``#`` comments are allowed below the force-field header and throughout the topology file.

Force-field file
^^^^^^^^^^^^^^^^

Start with the following records in order.

::

   molecular <number_of_elements> <symbols...>
   cutoff <r_c>
   types <number_of_types>
   <type_id> <symbol>
   ...
   pairs <number_of_pairs>
   <type_i> <type_j> <sigma> <epsilon>
   ...

* Give the positive real-space cutoff ``r_c`` in Å.
* Each type maps to one element. Several types can share an element.
* List each pair :math:`i\le j` once, including all cross terms.
  Give ``sigma`` in Å and ``epsilon`` in eV.
  Set ``epsilon`` to zero to disable LJ interactions for a pair.
  For positive ``epsilon`` use positive ``sigma``.

After ``pairs``, add the bonded parameter tables needed by the topology in any order.
Each table defines its own type IDs.

.. list-table::
   :header-rows: 1

   * - Force-field table
     - Parameter row
     - Topology table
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

Enter all angles and phases in degrees.
Use nonnegative force constants and amplitudes.
Angular differences in the harmonic energies are in radians.

* **Bond** — :math:`\tfrac12 k(r-r_0)^2`, with ``k`` in eV/Å² and positive ``r0`` in Å.
* **Angle** — :math:`\tfrac12 k(\theta-\theta_0)^2`, with ``k`` in eV/rad² and ``theta0`` from 0° to 180°.
  B is the vertex. Both arms must have nonzero length.
* **Proper dihedral** — :math:`K[1+\cos(n\phi-\delta)]`, with ``K`` in eV and positive integer ``n``.
  Measure the signed angle from B→A to C→D projected perpendicular to B→C, using the right-hand rule about B→C.
  Cis is 0° and trans is 180°.
* **Improper dihedral** — :math:`\tfrac12 k\Delta^2`, with ``k`` in eV/rad² and ``chi0`` from -180° to 180°.
  Atom I is the center. Select the images of J, K and L relative to I.
  Measure the signed angle from J→I to K→L about J→K as for a proper dihedral.
  Use the shortest angular displacement :math:`\Delta` from ``chi0``.

For charged sites, the default electrostatic solver uses three-dimensional Ewald summation with conducting boundaries and :math:`\alpha=3.5/r_c`.
To use particle-particle particle-mesh (PPPM), add ``pppm <spacing>`` after the ``pairs`` table.
The target mesh spacing is in Å and can range from 0.2 to 2.0 inclusive.

Topology file
^^^^^^^^^^^^^

Begin with ``atoms <number_of_atoms>`` followed by one ``type_id charge`` row per atom in :ref:`model.xyz <model_xyz>` order.
For :ref:`replicated structures <kw_replicate>`, use the expanded atom order.
Each type must match the atom's element.
Give charges in units of the elementary charge.
Any nonzero charge in ``model.xyz`` must match the topology.

Add the bonded tables and ``special_pairs`` in any order.
Use distinct atom indices within a record.
For each proper or improper dihedral, both consecutive triplets must define planes.
List each bond and angle once.
For a proper dihedral, reversing the chain gives the same term.
To sum Fourier terms, repeat the quartet with different type IDs.
For an improper, preserve the order of the four indices. Exchanging J and K reverses the sign of the angle.

Use ``special_pairs`` to list exclusions and scaled interactions explicitly.
Each row gives ``atom_i atom_j LJ_weight Coulomb_weight``.
List each unordered pair once, with both weights between 0 and 1 inclusive.
Other pairs retain ordinary nonbonded interactions.

Examples
--------

For a four-site carbon chain, use the following ``forcefield.in``.

::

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

In ``topology.in``, exclude LJ and primary-image Coulomb interactions for atoms one or two bonds apart.
Give both interactions half weight for atoms 0 and 3.

::

   atoms 4
   0 -0.10
   0 0.10
   0 0.10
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

Load the two files in ``run.in``.

::

   potential forcefield.in topology.in

Notes
-----

* Use an electrically neutral cell with three periodic directions.
  Each perpendicular cell height must remain greater than :math:`2r_c`.
  Keep each bond and each center-to-neighbor vector of an improper shorter than half the smallest cell height for an unambiguous periodic image.
* Ordinary LJ interactions are truncated without shifting at :math:`r_c`.
  Special pairs scale the full LJ and primary-image Coulomb interactions even beyond :math:`r_c`.
  Other periodic images retain their full Coulomb weights.
* :ref:`dump_xyz <kw_dump_xyz>` with ``charge`` and :ref:`add_efield <kw_add_efield>` use the topology charges.
