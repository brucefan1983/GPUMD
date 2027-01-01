.. _replica_restart:
.. index::
   single: gpumd output files; replica restart files

Replica restart files
=====================

.. only:: html

   .. index:: !remd_restart.meta, !prd_restart.meta, !prd_basin_restart.xyz

GPUMD writes a checkpoint at normal completion.
Keep the entire set together, with one replica file for each zero-based replica index.

* REMD (NVT and NPT) — ``remd_restart.meta`` and ``remd_replica_<index>_restart.xyz``.
* PRD — ``prd_restart.meta``, ``prd_replica_<index>_restart.xyz`` and ``prd_basin_restart.xyz``.

The files preserve atomic, thermostat and random-number states.
Replica XYZ files store positions in Å, masses in amu and velocities (``vel``) in Å/fs, with 17 significant digits.
REMD restores condition assignments and the exchange schedule, including each NPT box and pending barostat update.
PRD restores the reference basin, simulation phase, correlation progress and physical clock.

Example
-------

To continue the :ref:`NVT example <replica_run_in>`, replace the ``multi_replica`` line with::

  multi_replica remd replicas 8 exchange 1000 temp 300 450 resume remd

For PRD, append ``resume prd`` to the original ``multi_replica`` line.
Set ``run`` to the additional step count.
A prefix can include a directory, as in ``resume ../previous/remd``.
Output goes to the current working directory.

Notes
-----

* Keep ``model.xyz``, all potential files and the original settings in ``run.in``.
  Remove any positive ``equilibrate`` option before resuming REMD.
  For PRD, preserve the event, quench, dephasing and correlation settings.
* Keep ``dftd3`` and ``kspace`` settings unchanged, including whether a PPPM spacing was specified.
* Existing diagnostics and trajectories should end at the checkpoint.
  See :ref:`Replica dynamics <replica_output_files>` for files that append or overwrite.
* A split run can give different exchange outcomes or event times.
  In PRD the final block can be shorter than the event interval, adding a basin check.
