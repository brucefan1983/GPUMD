.. _dump_xyz:
.. index::
   single: dump.xyz (output file)

``dump.xyz``
===============

File containing per-atom data written by the :ref:`dump_xyz keyword <kw_dump_xyz>`.

The file name is chosen by the user, so ``dump.xyz`` is only a common convention rather than a
fixed name.
If the name given to :ref:`dump_xyz <kw_dump_xyz>` ends with a star (``*``), one file is written
per frame and the star is replaced by the step number.

Every frame contains the atomic species and positions.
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

File format
-----------
This file is in the `extended XYZ format <https://github.com/libAtoms/extxyz>`_.
By default, each new frame is appended to the file.
