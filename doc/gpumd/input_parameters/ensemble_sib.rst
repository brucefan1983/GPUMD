.. _kw_ensemble_sib:
.. _kw_nve_sib:
.. _kw_nvt_sib:
.. _kw_npt_sib:
.. _kw_nvt_lan_sib:
.. index::
   single: nvt_lan_sib (keyword in run.in)
   single: nve_sib (keyword in run.in)
   single: nvt_sib (keyword in run.in)
   single: npt_sib (keyword in run.in)
   single: SIB spin integrator

``ensemble`` (SIB)
======================

The semi-implicit B (SIB) integrator propagates the direction of each
``spin:R:3`` vector with the stochastic Landau--Lifshitz--Gilbert equation.
It preserves each vector's initial magnitude and uses
``mforce:R:3`` from a Spin potential as
:math:`\boldsymbol H=-\partial E/\partial\boldsymbol S`.

Syntax
------

::

  ensemble nve_sib [lattice on|off] [options]
  ensemble nvt_sib <T_1> <T_2> <T_coup> [lattice on|off] [options]
  ensemble nvt_lan_sib <T_1> <T_2> <T_coup> [options]
  ensemble npt_sib temp <T_1> <T_2> <pressure_control> [tperiod <tau_T>] [pperiod <tau_p>] [options]

Append the desired SIB options on the same line, after any :ref:`MTTK pressure controls <kw_ensemble_mttk>`::

  [alpha <value>] [gamma <value>] [stemp <value>] [seed <value>]

Parameters
----------

Use one NEP-spin potential, ``spin:R:3`` for every atom and a positive time step.
Only nonzero moments on elements in the model's ``spin_type`` evolve.

* ``nve_sib`` keeps the lattice fixed by default.
  With ``lattice on``, atoms evolve without a thermostat and ``alpha`` must be zero.
* ``nvt_sib`` thermostats the lattice with a Nosé-Hoover chain by default.
  Use ``lattice off`` to hold atomic positions and velocities fixed.
* ``nvt_lan_sib`` uses a Langevin thermostat for the lattice, with the same center-of-mass treatment as :ref:`nvt_lan_tspin <kw_nvt_lan_tspin>`.
* ``npt_sib`` evolves the atoms and cell with MTTK controls.

Temperature targets ramp linearly from ``T_1`` to ``T_2`` in K.
Use positive values for Nosé-Hoover chains. Langevin also accepts zero.
Both NVT forms require the lattice coupling period ``T_coup`` in steps (at least 1), even for a fixed lattice.

``alpha``
  Nonnegative dimensionless Gilbert damping (default 0). Zero disables both spin damping and spin noise.

``gamma``
  Positive gyromagnetic coefficient in :math:`(\mathrm{eV\,ps})^{-1}`, default :math:`2/\hbar\simeq3038.5`.

``stemp``
  Use ``-1`` to suppress noise while retaining damping, ``0`` to follow the ensemble target, or a positive temperature in K for a separate spin bath.
  The default is ``0`` except in ``nve_sib``, where only ``-1`` (default) or a positive value is allowed.

``seed``
  Positive integer random seed (default 12345). See :ref:`spin_restart`.

Output
------

None.

Examples
--------

Relax spins on a fixed lattice without thermal noise::

  ensemble nve_sib alpha 0.1

Thermostat only the spins at 300 K::

  ensemble nvt_sib 300 300 100 lattice off alpha 0.1

Run at 300 K with isotropic pressure control::

  ensemble npt_sib temp 300 300 iso 0 0 alpha 0.1

Notes
-----

For coupled ``nve_sib lattice on`` dynamics, monitor the sum of lattice kinetic and potential energies.
A zero spin remains zero. For variable magnitudes, see :ref:`GLSD <kw_ensemble_glsd>`.
