.. _kw_ensemble_glsd:
.. _kw_nve_glsd:
.. _kw_nvt_glsd:
.. _kw_npt_glsd:
.. _kw_nvt_lan_glsd:
.. index::
   single: nvt_lan_glsd (keyword in run.in)
   single: nve_glsd (keyword in run.in)
   single: nvt_glsd (keyword in run.in)
   single: npt_glsd (keyword in run.in)

``ensemble`` (GLSD)
=======================

Evolve both the directions and magnitudes of magnetic moments using generalized
Langevin spin dynamics (GLSD). A Spin potential and ``spin:R:3`` magnetic moments
in ``model.xyz`` are required. For fixed-magnitude dynamics, use
:ref:`SIB <kw_ensemble_sib>`.

The equation of motion follows P. W. Ma and S. L. Dudarev,
`Phys. Rev. B 86, 054416 (2012) <https://doi.org/10.1103/PhysRevB.86.054416>`_.

Syntax
------

::

  ensemble nve_glsd [lattice on|off] damping <value> [options]
  ensemble nvt_glsd <T_1> <T_2> <T_coup> [lattice on|off] damping <value> [options]
  ensemble nvt_lan_glsd <T_1> <T_2> <T_coup> damping <value> [options]
  ensemble npt_glsd temp <T_1> <T_2> <pressure_control> [tperiod <tau_T>] [pperiod <tau_p>] damping <value> [options]

Append the desired options on the same line. Use each keyword at most once.::

  [gamma <value>] [stemp <value>] [seed <value>] [midpoint_tol <value>] [midpoint_max_iter <N>]

Parameters
----------

* ``nve_glsd`` keeps the lattice fixed by default. Spins may exchange energy with their bath.
  To propagate atoms without a thermostat, use ``lattice on damping 0``.
  In this mode spin precession preserves each moment's length. Monitor the sum of potential and lattice kinetic energies.
* ``nvt_glsd`` uses a Nosé-Hoover chain for the lattice by default. Use ``lattice off`` to hold atomic positions and velocities fixed.
* ``nvt_lan_glsd`` uses a Langevin bath for the lattice with the center-of-mass treatment of :ref:`nvt_lan_tspin <kw_nvt_lan_tspin>`.
* ``npt_glsd`` evolves atoms and cell with :ref:`MTTK controls <kw_ensemble_mttk>`. Place all GLSD keywords after the MTTK parameters.

Targets vary linearly from ``T_1`` to ``T_2`` in K. Use positive values for Nosé-Hoover chains. Langevin also accepts zero.
Both NVT forms require the coupling period ``T_coup`` in steps (at least 1), even with ``lattice off``.

``damping``
  Required nonnegative dimensionless dissipation parameter.
  Zero disables spin damping and noise. The Cartesian mobility is
  :math:`\lambda=\mathtt{damping}\,\mathtt{gamma}^2\hbar` in :math:`\mu_B^2/(\mathrm{eV}\,\mathrm{ps})`.

``gamma``
  Positive precession coefficient in :math:`(\mathrm{eV}\,\mathrm{ps})^{-1}` (default :math:`2/\hbar\simeq3038.5`).
  Changing it at fixed ``damping`` also changes the mobility and noise amplitude.

``stemp``
  Use ``-1`` to suppress spin noise while retaining damping, ``0`` to follow the ensemble target or a positive temperature in K for a separate spin bath.
  The default is ``0`` except in ``nve_glsd``, where only ``-1`` (default) or a positive value is allowed.

``seed``
  Positive integer random seed (default 12345). See :ref:`spin_restart`.

``midpoint_tol``
  Positive relative tolerance (default ``1e-7``). Each component must change by at most
  ``midpoint_tol * (1 + abs(S_mid))``, with spin components in :math:`\mu_B`.

``midpoint_max_iter``
  Maximum corrections per step (positive integer, default 4).
  At the limit GPUMD accepts the last finite result even if the tolerance is unmet.

Output
------

The log reports mean and maximum iteration counts and the number of steps accepted without convergence.
If any steps fail to converge, reduce :ref:`time_step <kw_time_step>` or increase ``midpoint_max_iter`` and check the sensitivity of the observables.
Tight tolerances can reach the model's precision limit. A nonfinite result stops the run.

Examples
--------

Relax spins at fixed atomic positions::

  ensemble nve_glsd damping 0.01 midpoint_max_iter 20
  time_step 0.1
  run 1000

Couple spins and atoms at 300 K and save magnetic moments and forces::

  ensemble nvt_glsd 300 300 100 damping 0.01
  time_step 0.1
  dump_xyz 100 spin.xyz spin mforce
  run 1000

Notes
-----

Check time step and midpoint convergence for your system.
The potential must cover the range of moment magnitudes visited. Even zero moments can evolve under a field or noise.
