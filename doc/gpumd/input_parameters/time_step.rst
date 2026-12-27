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

* The next run uses the last time step of the preceding run unless you specify a new ``time_step``.
* Repeat the displacement limit for each run that needs adaptive time stepping.
* A one-parameter ``time_step`` command disables the displacement limit.
* Use a fixed time step for all MTTK ensembles, ``nvt_qtb``, ``npt_qtb``, ``nphug``, ``msst``, ``ti_as``, and ``ti_rs``.
* A fixed time step is also required for the ``table`` option of :ref:`add_force <kw_add_force>`, the ``path_integral`` mode of :ref:`plumed <kw_plumed>`, and :ref:`replica dynamics <replica_kw_time_step>`.
* The transport and time-correlation commands ``compute_msd``, ``compute_sdc``,
  ``compute_dos``, ``compute_ic``, ``compute_hac``, ``compute_viscosity``,
  ``compute_shc``, ``compute_gkma``, ``compute_hnema``, ``compute_hnemd``,
  ``compute_hnemdec``, and ``compute_dpdt`` require a fixed time step.
