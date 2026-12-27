.. _molecular_potential:
.. index::
   single: Fixed-topology molecular force field

Fixed-topology molecular force field
====================================

Use ``molecular`` for Lennard-Jones (LJ) interactions, fixed charges and explicit bonded interactions.
Pass the force-field file before the topology file in :ref:`potential <kw_potential>`.

File format
-----------

Start each table with its name and record count. Include each table once.
Number types consecutively from zero within each table.
Blank lines and whitespace-separated ``#`` comments are allowed below the force-field header and throughout the topology file.

Force-field file
^^^^^^^^^^^^^^^^

Start with these records in order.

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
  Give nonnegative values for ``sigma`` in Å and ``epsilon`` in eV.
  Zero ``epsilon`` disables LJ interactions for the pair. Positive ``epsilon`` requires positive ``sigma``.

After ``pairs``, add the required bonded parameter tables in any order.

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

For charged sites, the default is three-dimensional Ewald summation with conducting boundaries.
To use PPPM, add ``pppm <spacing>`` after the ``pairs`` table with a mesh spacing of 0.2 to 2.0 Å.

Topology file
^^^^^^^^^^^^^

Begin with ``atoms <number_of_atoms>`` followed by one ``type_id charge`` row per atom.
Number atoms from zero in :ref:`model.xyz <model_xyz>` order, using the expanded order after :ref:`replicate <kw_replicate>`.
Match each atom's element and any nonzero charge in ``model.xyz``.
Give charges in units of the elementary charge.

Add the bonded tables and ``special_pairs`` in any order.
Use distinct atom indices within a record.
For each proper or improper dihedral, both consecutive triplets must define planes.
List each bond and angle once.
For a proper dihedral, reversing the chain gives the same term.
To sum Fourier terms, repeat the quartet with different type IDs.
For an improper, preserve the order of the four indices. Exchanging J and K reverses the sign of the angle.

List each excluded or scaled pair once in ``special_pairs`` as ``atom_i atom_j LJ_weight Coulomb_weight``.
Both weights range from 0 to 1 inclusive. Unlisted pairs retain full nonbonded interactions.

Examples
--------

Copy ``chain.xyz``, ``chain.ff`` and ``chain.top`` from the
`four-site carbon chain example <https://github.com/brucefan1983/GPUMD/tree/master/tests/regression/gpumd/fixtures/molecular>`_.
Rename ``chain.xyz`` to ``model.xyz`` and load the force field and topology in ``run.in``.

::

   potential chain.ff chain.top

In ``chain.top``, the ``special_pairs`` table excludes LJ and primary-image Coulomb interactions
for atoms one or two bonds apart. The row ``0 3 0.5 0.5`` gives both interactions half weight for the end atoms.

Notes
-----

* Use an electrically neutral cell with three periodic directions.
  Each perpendicular cell height must remain greater than :math:`2r_c`.
  Keep each bond and each center-to-neighbor vector of an improper shorter than half the smallest cell height for an unambiguous periodic image.
* Ordinary LJ interactions are truncated without shifting at :math:`r_c`.
  Special pairs scale the full LJ and primary-image Coulomb interactions even beyond :math:`r_c`.
  Other periodic images retain their full Coulomb weights.
* :ref:`dump_xyz <kw_dump_xyz>` with ``charge`` and :ref:`add_efield <kw_add_efield>` use the topology charges.
