.. _spin_restart:

``restart.xyz`` (spin)
======================

See :ref:`restart_xyz` for the general restart instructions.

Use ``dump_restart <interval>`` to save the current cell and per-atom state.
To start another simulation, copy ``restart.xyz`` to ``model.xyz``, provide the
potential and the desired ``run.in``, and run GPUMD normally. Do not generate
new atomic velocities if you want to reuse the saved values. For example::

  potential nep.txt
  ensemble nvt_glsd 300 300 100 damping 0.01 seed 913
  time_step 0.1
  dump_restart 1000
  run 10000

The file contains positions, masses, atomic velocities, groups and magnetic
moments. When TSPIN spin velocities are initialized, it also contains
``spin_vel:R:3``. TSPIN reuses these velocities; when they are absent, it
starts them at zero in NVE or initializes them at the initial bath temperature.
Starting SIB or GLSD discards previous TSPIN velocities. A restart written during either ensemble
omits ``spin_vel``, and a subsequent TSPIN run initializes fresh velocities.

As with ordinary GPUMD restart, this is a physical-state snapshot.
NHC/MTTK internal variables, the execution clock, temperature/pressure ramp
progress, and legacy spin-bath random-number state are not saved.
Thermostats and barostats are initialized from the new input, and ramps span
the newly requested run.
Choose the initial temperature/pressure for the stage you want to simulate.
The resulting trajectory need not match an uninterrupted simulation.

The fixed-lattice, Nosé-Hoover and MTTK SIB/GLSD modes initialize their
noise sequence from ``seed`` for each ``run``.
Reusing the same seed repeats the sequence from its beginning; choose another
seed when a different sequence is desired. Within the same GPUMD process,
atomic and spin coordinates remain current across run boundaries, and TSPIN
also reuses current spin velocities. Writing restart output does not update
or control the integrator's physical state.

For ``nvt_lan_tspin``, ``nvt_lan_sib`` and ``nvt_lan_glsd``, the optional
XYZ header field ``spin_langevin_step`` records the number of completed
coupled Langevin steps. It starts at zero when absent, advances once per
step, and is retained across runs and in ``restart.xyz``. Reuse the same
seed and atom ordering to continue both lattice and spin noise. Also match
the timestep and target-temperature schedule to continue the same protocol.
Each new ``run`` starts its specified ramp at its own initial temperature.
