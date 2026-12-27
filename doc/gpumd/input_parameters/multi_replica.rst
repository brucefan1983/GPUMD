.. _kw_multi_replica:
.. _replica_kw_multi_replica:
.. index::
   single: multi_replica (keyword in run.in)

``multi_replica``
=====================

Use separate copies of one system for replica-exchange molecular dynamics (REMD) or parallel replica dynamics (PRD).

.. toctree::
   :maxdepth: 1

   multi_replica_remd
   multi_replica_prd

Syntax
------

::

  multi_replica <mode> replicas <number> [<per_gpu>] <options>

Parameters
----------

Choose :ref:`remd <replica_remd>` or :ref:`prd <replica_prd>` and supply the corresponding options.

.. _replica_batched_integration:

``number`` is the total replica count.
GPUMD distributes replicas round-robin across visible GPUs on one node and automatically batches eligible NVT REMD and PRD runs.
The optional capacity ``per_gpu`` defaults to the minimum required, the replica count divided by the number of visible GPUs and rounded up.

Output
------

Both modes write :ref:`diagnostics <replica_output_files>` and, on normal completion, :ref:`restart files <replica_restart>`.
Request trajectories with :ref:`dump_xyz <replica_kw_dump_xyz>`.

Examples
--------

.. _replica_run_in:

For eight NVT replicas at geometrically spaced temperatures from 300 to 450 K, use this ``run.in`` file::

  potential nep.txt
  time_step 0.5
  ensemble nvt_bdp 300 450 100
  multi_replica remd replicas 8 exchange 1000 temp 300 450 equilibrate 200000
  dump_xyz -1 0 5000 trajectory.xyz velocity
  run 2000000

Each replica runs 200000 equilibration and 2000000 production steps.
Four visible GPUs would each hold two replicas.
See also the :ref:`PRD example <replica_prd>`.

Notes
-----

.. _replica_model_xyz:

Input files
^^^^^^^^^^^

Run ``gpumd`` in the directory containing :ref:`run.in <run_in>`, :ref:`model.xyz <model_xyz>` and the potential files.
Fresh runs use the same structure, masses and box for all replicas and generate new velocities, even when ``model.xyz`` contains velocities.
Resumed runs restore each replica from its checkpoint.

.. _replica_input_parameters:

Supported input commands
^^^^^^^^^^^^^^^^^^^^^^^^

Specify one ``potential``, one ``multi_replica``, one ``ensemble`` and a single final ``run``.
The only optional commands are ``time_step``, ``dump_xyz``, ``kspace`` and ``dftd3``.

.. _replica_kw_potential:

Potential
~~~~~~~~~

Use one :ref:`potential <kw_potential>` command as in ordinary MD.
ILP and molecular potentials require two filenames.

NVT REMD and PRD support all built-in potentials except spin and temperature-dependent models.
NPT REMD also excludes qNEP, vdW models, FCP, molecular potentials and ReaxFF.
qNEP and vdW models require periodic boundaries in all three directions.
Energy NEP and qNEP models support the optional :ref:`dftd3 <kw_dftd3>` correction.

.. _replica_kw_time_step:

Time step
~~~~~~~~~

Use a fixed :ref:`time step <kw_time_step>` in fs (positive, default 1).

.. _replica_kw_ensemble:

Thermostat
~~~~~~~~~~

PRD and NVT REMD use the :ref:`ensemble <kw_ensemble>` command with ``nvt_bdp`` and a fixed simulation box::

  ensemble nvt_bdp <T_start> <T_end> <T_coup>

This is the stochastic velocity-rescaling thermostat of Bussi, Donadio, and Parrinello [Bussi2007b]_.
Temperatures are in K and must be positive.
``T_coup`` is the thermostat relaxation time divided by the time step and must be at least 1.

* For REMD, match the temperatures to the ladder endpoints.
* For PRD, set both temperatures to the same value.

The thermostat uses :math:`3N` degrees of freedom for NVT REMD and :math:`3N-3` for PRD.
PRD removes center-of-mass motion and requires at least two atoms.

NPT REMD uses BDP with the SCR barostat, zero center-of-mass momentum,
and :math:`3N-3` thermal degrees of freedom.
See :ref:`NPT ensemble syntax <replica_remd_npt>`.

.. _replica_kw_kspace:

Electrostatics
~~~~~~~~~~~~~~

For qNEP and vdW models, :ref:`kspace <kw_kspace>` selects ``pppm`` (the default) or ``ewald``.
The optional PPPM mesh spacing has the same meaning and allowed range as in ordinary MD.
The method and an explicitly supplied spacing must match when :ref:`resuming <replica_restart>`.

.. _replica_kw_run:

Run length
~~~~~~~~~~

Choose a positive step count for :ref:`run <kw_run>`.

* REMD production steps per replica, excluding initial equilibration.
* PRD correlation and parallel MD steps, excluding dephasing and minimization.

On resume, specify additional steps beyond the saved state.

.. _replica_kw_dump_xyz:

Trajectory output
~~~~~~~~~~~~~~~~~

Use at most one ``dump_xyz`` command.
Give a positive interval and a filename without a trailing ``*``.
Use ``-1 0`` to select all atoms.

REMD writes a frame every ``interval`` production steps::

  dump_xyz -1 0 <interval> <filename> [velocity] [mass] [force] [potential] [virial]

PRD writes only quenched positions at the initial basin and accepted transitions.
Use 1 as the interval placeholder::

  dump_xyz -1 0 1 <filename>

See :ref:`replica_trajectory` for filenames and frame contents.
