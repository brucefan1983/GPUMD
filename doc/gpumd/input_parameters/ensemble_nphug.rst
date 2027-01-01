.. _nphug:
.. _kw_ensemble_nphug:
.. index::
   single: nphug (keyword in run.in)
   single: NPHug integrator

``ensemble`` (NPHug)
========================

The Hugoniot thermostat adjusts the temperature to approach the Hugoniot at a specified stress [Ravelo2004]_.

Syntax
------

::

  ensemble nphug <direction> <p_1> <p_2> [tperiod <tau_T>] [pperiod <tau_p>] [p0 <P>] [v0 <V>] [e0 <E>]

Parameters
----------

* Choose ``iso``, ``aniso`` or ``tri`` as in :ref:`MTTK <kw_ensemble_mttk>`, or specify one or more normal components (``x``, ``y``, ``z``).
  Set both pressures following each direction to the target in GPa.
  For ``iso``, ``aniso`` and ``tri``, the Hugoniot thermostat and the default ``p0`` use the mean normal pressure.
  For individual axes, both use the last component specified, such as :math:`P_{zz}` for ``x 0 0 z 300 300``.
* Thermostat and barostat periods default to 100 and 1000 time steps, respectively.
* The reference pressure ``p0`` (GPa), cell volume ``v0`` (Å³) and total energy ``e0`` (eV) default to their initial values.

Output
------

None.

Examples
--------

Apply 300 GPa along x::

  ensemble nphug x 300 300

Notes
-----

Use a fixed :ref:`time step <kw_time_step>`.
