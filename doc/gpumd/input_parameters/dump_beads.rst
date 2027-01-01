.. _kw_dump_beads:
.. index::
   single: dump_beads (keyword in run.in)

``dump_beads``
==================

Write bead positions and optional velocities and forces in a PIMD run.

Syntax
------

.. code::

   dump_beads <interval> <has_velocity> <has_force>

Parameters
----------

Set ``interval`` to a positive number of MD steps.
For each integer flag, use zero to omit and a nonzero value to include the corresponding quantity.

.. _beads_output:

Output
------

Append one frame per bead to the corresponding ``beads_dump_<k>.xyz`` file in `extended XYZ format <https://github.com/libAtoms/extxyz>`_.
Bead indices run from 0 to ``num_beads - 1``.
The header gives the time (fs), periodic boundary flags and cell (Å).
Each atom row gives the species and position (Å), optionally followed by velocity (Å/fs) and force (eV/Å).

Examples
--------

Write positions and velocities every 100 steps::

   dump_beads 100 1 0

Notes
-----

Use :ref:`dump_xyz <kw_dump_xyz>` for centroids in :ref:`path integral runs <kw_ensemble_pimd>`.
