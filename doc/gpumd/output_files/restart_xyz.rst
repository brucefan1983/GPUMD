.. _restart_xyz:
.. index::
   single: restart.xyz (output file)

``restart.xyz``
===============

The :ref:`dump_restart command <kw_dump_restart>` writes the simulation cell and atomic data, including positions and velocities, to this file at the specified interval.
Each write overwrites the previous contents.

File format
-----------
The file uses the :ref:`model.xyz <model_xyz>` format with species, positions, masses, velocities, and any group labels.
See :ref:`Spin restart <spin_restart>` for spin fields.
Restore any required input charges separately.
For :ref:`path-integral runs <kw_ensemble_pimd>`, the file saves centroid positions and velocities.
It cannot restore the individual beads.

Continuing a simulation
-----------------------

Use a copy of ``restart.xyz`` as ``model.xyz`` in the next run directory.
Supply the potential and set the ensemble, time step and outputs in ``run.in``.
Omit ``velocity`` to use the saved velocities. Thermostat targets still apply.
The trajectory can differ from an uninterrupted run.
