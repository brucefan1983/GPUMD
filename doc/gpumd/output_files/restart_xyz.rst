.. _restart_xyz:
.. index::
   single: restart.xyz (output file)

``restart.xyz``
===============

Use the latest configuration saved by :ref:`dump_restart <kw_dump_restart>` to continue a simulation.

File format
-----------
The file uses the :ref:`model.xyz <model_xyz>` format with species, positions, masses, velocities, and any group labels.
See :ref:`Spin restart <spin_restart>` for spin fields.
Restore any required input charges separately.
For :ref:`path-integral runs <kw_ensemble_pimd>`, the file saves only centroid positions and velocities.

Continuing a simulation
-----------------------

Use a copy of ``restart.xyz`` as ``model.xyz`` in the next run directory.
Supply the potential and set the ensemble, time step and outputs in ``run.in``.
Omit ``velocity`` to use the saved velocities. Thermostat targets still apply.
The trajectory can differ from an uninterrupted run.
