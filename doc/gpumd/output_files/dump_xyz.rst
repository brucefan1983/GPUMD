.. _dump_xyz:
.. index::
   single: dump.xyz (output file)

``dump.xyz``
===============

Use :ref:`dump_xyz <kw_dump_xyz>` to choose the filename and :ref:`writing mode <dump_xyz_writing>`.

File format
-----------

Each frame uses the `extended XYZ format <https://github.com/libAtoms/extxyz>`_ and contains the atomic species and positions.
The ``pos:R:3`` columns contain wrapped positions by default.
The ``unwrapped_position`` option keeps wrapped positions in ``pos:R:3`` and adds
unwrapped positions in ``unwrapped_position:R:3``.
The ``unwrapped_position_only`` option writes only unwrapped positions in ``pos:R:3``
and adds ``position_mode=unwrapped`` to the frame header.

The frame header describes the whole system even when ``group`` restricts the atom list.
It includes ``Time`` in fs, periodic boundary flags, the cell and the following quantities.

* ``energy`` is the potential energy in eV.
* ``virial`` is the cell virial in eV with the upper triangle mirrored into the lower triangle.
* ``stress`` is the pressure tensor in eV/Å³ with the same sign as in :ref:`thermo.out <thermo_out>`.
* For spin simulations, ``spin_virial`` gives the full sum of the per-atom virials in eV,
  in row-major order ``xx xy xz yx yy yz zx zy zz``.

In :ref:`path-integral runs <kw_ensemble_pimd>`, positions and velocities are bead averages (centroids).
GPUMD averages potential energies and forces over the beads and uses path-integral estimators for virial and pressure.

Read the atom columns in the order given by ``Properties``.
Both ``bec:R:9`` and ``virial:R:9`` use row-major order ``xx xy xz yx yy yz zx zy zz``.
The following options use different field names:

.. list-table::
   :header-rows: 1
   :widths: 32 38 30

   * - Option
     - Field
     - Unit
   * - ``velocity``
     - ``vel:R:3``
     - Å/fs
   * - ``force``
     - ``forces:R:3``
     - eV/Å
   * - ``potential``
     - ``energy_atom:R:1``
     - eV
   * - ``spin_velocity``
     - ``spin_vel:R:3``
     - muB/fs
   * - ``group_labels``
     - ``group:I:M``
     - One ID per method

Positions are in Å, masses in amu, charges and BECs in e, magnetic moments in muB, magnetic forces in eV/muB and virials in eV.

.. _per_atom_virial:

For site energies :math:`U_j` and :math:`\boldsymbol r_{ij}=\boldsymbol r_j-\boldsymbol r_i`, the per-atom virial is [Fan2015]_ [Gabourie2021]_

.. math::

   \mathbf W_i = \sum_{j\ne i} \boldsymbol r_{ij}\otimes
   \frac{\partial U_j}{\partial \boldsymbol r_{ji}}.

The per-atom tensor can be asymmetric. Use all nine components to reconstruct the heat current.
