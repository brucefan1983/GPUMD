.. _restart_xyz:
.. index::
   single: restart.xyz (output file)

``restart.xyz``
===============

Use the latest configuration saved by :ref:`dump_restart <kw_dump_restart>` to continue a simulation.

File format
-----------

The file uses the :ref:`model.xyz <model_xyz>` format with species, positions, masses, velocities, and any group labels.
Restore any required input charges separately.
For :ref:`path-integral runs <kw_ensemble_pimd>`, the file saves only centroid positions and velocities.

Continuing a simulation
-----------------------

Use a copy of ``restart.xyz`` as ``model.xyz`` in the next run directory.
Supply the potential and set the ensemble, time step and outputs in ``run.in``.
Omit ``velocity`` to use the saved velocities. Set any temperature and pressure targets for the new stage.
The clock, ramps, thermostat and barostat variables start anew.

.. _spin_restart:

Spin simulations
----------------

The file also includes magnetic moments.

* :ref:`TSPIN <kw_ensemble_tspin>` saves and reuses initialized ``spin_vel:R:3`` values across restarts and successive runs.
  Without these values it initializes spin velocities at the initial bath temperature, or at zero in NVE.
* Starting :ref:`SIB <kw_ensemble_sib>` or :ref:`GLSD <kw_ensemble_glsd>` discards earlier TSPIN velocities.
  Restart files written during these runs omit ``spin_vel``.

Each stochastic spin run starts its noise sequence from ``seed``. Change the seed for a different sequence.

For example, resume GLSD at 300 K and save the state every 1000 steps::

  potential nep.txt
  ensemble nvt_glsd 300 300 100 damping 0.01 seed 913
  time_step 0.1
  dump_restart 1000
  run 10000
