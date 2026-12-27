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

The ``Properties`` field lists the selected per-atom quantities.
The frame header describes the whole system even when ``group`` restricts the atom list.
It gives the time, periodic boundary flags, cell and, for classical MD:

* ``energy`` is the potential energy in eV.
* ``virial`` is the cell virial in eV with the upper triangle mirrored into the lower triangle.
* ``stress`` is the pressure tensor in eV/Å³ with the same sign as in :ref:`thermo.out <thermo_out>`.
* For spin simulations, ``spin_virial`` gives the full sum of the per-atom virials in eV,
  in row-major order ``xx xy xz yx yy yz zx zy zz``.

Read the atom columns in the order given by ``Properties``.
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
