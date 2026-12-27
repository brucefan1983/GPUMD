.. _spin_restart:

``restart.xyz`` (spin)
======================

Follow the :ref:`general restart procedure <restart_xyz>` to resume from ``restart.xyz``.
The file includes magnetic moments in addition to the cell and atomic data.

Spin velocities
---------------

* :ref:`TSPIN <kw_ensemble_tspin>` saves and reuses initialized ``spin_vel:R:3`` values across restarts and successive runs.
  Without these values it initializes spin velocities at the initial bath temperature, or at zero in NVE.
* Starting :ref:`SIB <kw_ensemble_sib>` or :ref:`GLSD <kw_ensemble_glsd>` discards earlier TSPIN velocities.
  Restart files written during these runs omit ``spin_vel``.

Continuing a simulation
-----------------------

Set the initial temperature and pressure for the next stage.
A restart restores the physical state. The clock, ramps, thermostat and barostat variables start anew.
Each stochastic spin run starts its noise sequence from ``seed``. Change the seed for a different sequence.

For example, after copying ``restart.xyz`` to ``model.xyz``, resume GLSD at 300 K and save the state every 1000 steps::

  potential nep.txt
  ensemble nvt_glsd 300 300 100 damping 0.01 seed 913
  time_step 0.1
  dump_restart 1000
  run 10000
