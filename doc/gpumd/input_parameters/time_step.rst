.. _kw_time_step:
.. index::
   single: time_step (keyword in run.in)

``time_step``
=================

Set the integration time step, optionally with a displacement limit for adaptive time stepping.

Syntax
------

::

  time_step <dt_in_fs> [<max_distance_per_step>]

Parameters
----------

* ``dt_in_fs``: Time step in fs. The default is 1 fs.
* ``max_distance_per_step``: Optional positive displacement limit in Å per step.
  When supplied, the time step is reduced as needed based on the largest atomic speed.
  By default, this limit is not applied.

Output
------

None.

Examples
--------

Use a fixed time step of 0.5 fs::

  time_step 0.5

Use a time step of at most 2 fs with a displacement limit of 0.05 Å per step::

  time_step 2.0 0.05

Notes
-----

* The current time-step value is retained from one run to the next unless a new ``time_step`` command is given.
* The displacement limit applies only to the current run.
  Repeat the full two-parameter command before each run that needs adaptive time stepping.
* A one-parameter ``time_step`` command disables the displacement limit.
* Adaptive stepping is not supported by MTTK, NPT-QTB, NPHug, or MSST.
* The transport and time-correlation commands ``compute_msd``, ``compute_sdc``,
  ``compute_dos``, ``compute_ic``, ``compute_hac``, ``compute_viscosity``,
  ``compute_shc``, ``compute_gkma``, ``compute_hnema``, ``compute_hnemd``,
  ``compute_hnemdec``, and ``compute_dpdt`` require a fixed time step.
