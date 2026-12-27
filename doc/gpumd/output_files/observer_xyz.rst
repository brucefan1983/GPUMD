.. _observer_xyz:
.. index::
   single: observer.xyz (output file)

``observer.xyz``
================

The :ref:`dump_observer <kw_dump_observer>` command writes positions and, optionally, velocities and forces for each NEP model.
See the command for model numbering and filenames.

File format
-----------

Each model's file contains appended `extended XYZ <https://github.com/libAtoms/extxyz>`_ frames.
The energy, virial and forces come from that model alone, excluding external forces.
The ``stress`` field is the pressure tensor in eV/Å³, including the kinetic contribution.
