.. _msst:
.. _kw_ensemble_msst:
.. index::
   single: msst (keyword in run.in)
   single: MSST integrator

``ensemble`` (MSST)
=======================

Use the multi-scale shock technique (:term:`MSST`) to simulate a shock at a prescribed speed [Reed2003]_.

Syntax
------

::

  ensemble msst <direction> <speed> qmass <Q> mu <mu> [tscale <fraction>] [p0 <P>] [v0 <V>] [e0 <E>]

Parameters
----------

* Choose ``x``, ``y`` or ``z`` perpendicular to the transverse plane and give the shock speed in km/s.
* ``qmass`` sets the positive cell mass in :math:`\mathrm{amu}^2/\mathrm{Å}^4` and controls the compression rate.
* ``mu`` sets the nonnegative artificial viscosity in :math:`\sqrt{\mathrm{amu}\,\mathrm{eV}}/\mathrm{Å}^2`.
* ``tscale`` transfers a fraction of the kinetic energy to cell motion. Use a value from 0 (default) to less than 1.
* The reference pressure ``p0`` (GPa), cell volume ``v0`` (Å³) and total energy ``e0`` (eV) default to their initial values.

Output
------

None.

Examples
--------

Drive a 15 km/s shock along x::

  ensemble msst x 15 qmass 10000 mu 10

Notes
-----

Use a fixed :ref:`time step <kw_time_step>`.
