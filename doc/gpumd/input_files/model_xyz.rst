.. _model_xyz:
.. index::
   single: gpumd input files; Simulation model
   single: gpumd input files; Atomic configuration
   single: model.xyz

Simulation model (``model.xyz``)
================================

The ``model.xyz`` file supplies the initial atomic configuration, simulation cell, and boundary conditions.
It uses the `extended XYZ format <https://github.com/libAtoms/extxyz>`_: one atom-count line, one header line, and one line per atom.

File format
-----------

Line 1: atom count
^^^^^^^^^^^^^^^^^^

Give the atom count :math:`N` as a positive integer.
The system must contain at least two atoms after any :ref:`replication <kw_replicate>`.

Line 2: header
^^^^^^^^^^^^^^

The header contains space-separated ``keyword=value`` pairs.
Enclose a value containing several items in double quotes.
Header text is case-insensitive, and spaces around ``=`` or inside the quotes are allowed.
GPUMD reads the following fields; other header fields are ignored.

* ``lattice="ax ay az bx by bz cx cy cz"`` (required) gives the Cartesian components of the three cell vectors in Å.
  For a diagonal cell, all three diagonal entries must be positive.
* ``properties=property_name:data_type:number_of_columns:...`` (required): the names, types, and column counts of the per-atom data.
  Join successive properties with colons, in the order used on each atom line.
  ``S``, ``R``, and ``I`` denote strings, real numbers, and integers.
* ``pbc="pbc_a pbc_b pbc_c"`` (optional): ``T`` for periodic or ``F`` for free boundaries along each cell vector.
  The default is ``pbc="T T T"``.

Line 3 onward: per-atom data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Provide exactly :math:`N` atom lines, each with the columns declared by ``properties``.
The supported properties are:

.. list-table::
   :header-rows: 1
   :widths: 27 26 12 35

   * - Property
     - Quantity
     - Unit
     - Requirement or default
   * - ``species:S:1``
     - Chemical symbol
     -
     - Required
   * - ``pos:R:3``
     - Cartesian position
     - Å
     - Required
   * - ``mass:R:1``
     - Atomic mass
     - amu
     - Default mass for the element
   * - ``charge:R:1``
     - Atomic charge
     - e
     - Zero
   * - ``vel:R:3``
     - Cartesian velocity
     - Å/fs
     - Optional
   * - ``spin:R:3``
     - Magnetic moment
     - muB
     - Required for NEP-spin
   * - ``spin_vel:R:3``
     - Spin velocity
     - muB/fs
     - Optional; requires ``spin:R:3``
   * - ``group:I:M``
     - Group labels
     -
     - Optional; :math:`M` grouping methods

Here, amu is the unified atomic mass unit, e is the elementary charge, and muB is the Bohr magneton.
Supply ``vel`` to use your own velocities. Otherwise :ref:`velocity <kw_velocity>` sets the initial temperature (default 300 K).

.. _grouping_methods:

Grouping methods
----------------

``group:I:M`` supplies one group label per atom for each of :math:`M` independent grouping methods, numbered from 0 to :math:`M-1` in column order.
Within each method, every atom belongs to the group identified by its label, which must be an integer from 0 to :math:`N-1`.
The method number selects a partition of the atoms; the group label selects one group within that partition.

These labels remain attached to the atoms as they move; group membership is not recalculated from their current positions.
If the ``group`` property is omitted, no grouping methods are defined.

Example
-------

Four atoms with periodic boundaries along x and two grouping methods::

   4
   pbc="T F F" lattice="12 0 0 0 4 0 0 0 4" properties=species:S:1:pos:R:3:group:I:2
   C   0 0 0  0 0
   Si  3 0 0  0 1
   C   6 0 0  1 0
   Si  9 0 0  1 1

Method 0 groups the first two atoms together and the last two together.
Method 1 groups atoms by element (C in group 0, Si in group 1).

Notes
-----

For standalone LJ, Tersoff, SW, EAM, and ADP potentials, the cell thickness in each periodic direction must exceed :math:`2(r_c + s)`, where :math:`r_c` is the largest cutoff and :math:`s = 1` Å is the neighbor-list skin.
Standard NEP models can use explicit periodic images for smaller cells.

For NEP-spin, supply ``spin:R:3`` exactly once.
Use Cartesian magnetic moments in the same convention as the training data.
GPUMD reads these vectors without normalizing them. Elements excluded by ``spin_type`` contribute to the geometry but have zero effective spin and magnetic force.
Magnetic force is the negative energy derivative with respect to spin (eV/muB).
The torque is the cross product of spin and magnetic force (eV).
Give external magnetic induction in tesla (T).
