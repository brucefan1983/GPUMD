.. _kw_multi_replica_prd:
.. _replica_prd:
.. index::
   single: multi_replica prd (keyword in run.in)

``multi_replica`` (PRD)
===========================

Use parallel replica dynamics (PRD) [Voter1998]_ to accelerate transitions between basins.

Syntax
------

::

  multi_replica prd replicas <number> [<per_gpu>] event <interval> dephase <steps> correlate <steps> distance <threshold> [options]

Parameters
----------

Use a positive replica count and a fixed-temperature :ref:`nvt_bdp <replica_kw_ensemble>` ensemble.

* ``event`` sets the positive interval in MD steps between basin checks.
* ``dephase`` sets the nonnegative number of consecutive steps required in the basin before parallel dynamics.
  Escaping replicas return to their starting configuration and retry with new velocities.
  Velocities are randomized once per attempt.
* ``correlate`` sets the nonnegative number of consecutive steps without escape required before dephasing, initially and after each transition.
  A zero count disables the corresponding correlation or dephasing stage.
* ``distance`` sets the positive escape threshold in Å.
  An escape occurs when the largest atomic displacement between quenched configurations reaches this threshold.
  Minimum images apply, so use less than half the smallest periodic box thickness.

The same line can include the following options.

* ``quench <force_tolerance> <max_steps>`` sets the FIRE tolerance in eV/Å and step limit (both positive, default ``1e-4 1000``).
  Choose enough steps to bring the largest absolute force component below the tolerance.
* ``max_dephase_retries <number>`` limits dephasing rounds, including the first attempt (positive, default 1000).
* ``resume <prefix>`` restores the :ref:`restart files <replica_restart>`.

Output
------

See :ref:`prd_events.out <replica_prd_events>` for transition times and the discrete-time clock [Aristoff2014]_, and :ref:`replica_trajectory` for quenched configurations.

Examples
--------

::

  potential nep.txt
  time_step 1
  ensemble nvt_bdp 300 300 100
  multi_replica prd replicas 8 event 10 dephase 5000 correlate 1000 distance 0.5
  dump_xyz -1 0 1 prd_events.xyz
  run 100000

Notes
-----

The displacement test uses the supplied atom order and coordinates without fitting rotations or translations.
Escapes followed by a return within one block can be missed.
Use ``event 1`` for step resolution or choose a longer interval well below the mean escape time to reduce quenches.
The :ref:`run length <replica_kw_run>` counts correlation and parallel MD steps.
