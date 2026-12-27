.. _kw_ensemble_tspin:
.. _kw_nve_tspin:
.. _kw_nvt_tspin:
.. _kw_npt_tspin:
.. _kw_nvt_lan_tspin:
.. index::
   single: nvt_lan_tspin (keyword in run.in)
   single: nve_tspin (keyword in run.in)
   single: nvt_tspin (keyword in run.in)
   single: npt_tspin (keyword in run.in)
   single: TSPIN integrator

``ensemble`` (TSPIN)
========================

Use TSPIN to propagate the Cartesian spin coordinates of a Spin potential.
Use ``nve_tspin`` for unthermostatted spin--lattice dynamics at fixed cell and
``nvt_lan_tspin`` to couple both sets of velocities to Langevin baths.
The ``nvt_tspin`` and ``npt_tspin`` ensembles use a spin Nosé-Hoover chain.
The lattice uses a Nosé-Hoover chain in ``nvt_tspin`` and :ref:`MTTK temperature and pressure control <kw_ensemble_mttk>` in ``npt_tspin``.

Syntax
------

For fixed-cell dynamics with moving atoms, use::

    ensemble nve_tspin [mass_factor <value> | mass_factor <element> <value> ...]
    ensemble nvt_lan_tspin <T_1> <T_2> <T_coup> [mass_factor <value> | mass_factor <element> <value> ...] [seed <value>]

Both ensembles use velocity Verlet for the lattice and Cartesian spins.
In NVE, a missing ``spin_vel:R:3`` starts at zero. The conserved energy is
the potential energy plus the lattice and spin kinetic energies. Add
:math:`\sum_i m_i f_i |\dot{\boldsymbol S}_i|^2/2` to the lattice kinetic and
potential energies when checking conservation, using natural units and the
per-atom mass factor :math:`f_i`. Standard thermodynamic output includes
only the lattice contribution to kinetic energy.
For velocities from ``dump_xyz`` in per-fs units, multiply each velocity
by 10.18051 before evaluating the kinetic energy in eV with masses in Da.

In Langevin dynamics, independent Gaussian increments act on each mobile
atom and each active spin velocity. The latter uses mass :math:`m_i f_i`.
Each bath brackets the Verlet step with two Ornstein--Uhlenbeck half steps
at the current target temperature. Each half step multiplies the velocity by
:math:`c=\exp[-1/(2T_{\rm coup})]` and adds a Gaussian with variance
:math:`(1-c^2)k_{\rm B}T/m` per component. After each half step, the lattice velocities have their mass-weighted
mean subtracted, as in ``nvt_lan``. When a nonempty group is fixed, its atoms
stay at rest and mobile atoms retain their thermal velocities without this
projection. Spin velocities are thermostatted independently in both cases.
At zero target temperature the random increment vanishes. The two targets must be finite and nonnegative and ``T_coup >= 1``
is measured in steps. ``seed`` also selects the bath noise when initial
spin velocities are provided. See :ref:`spin_restart` for continuation.

For Nosé-Hoover fixed-cell NVT dynamics, use::

    ensemble nvt_tspin <T_1> <T_2> <T_coup> [lattice on|off] [mass_factor <value> | mass_factor <element> <value> ...] [seed <value>]

For pressure-controlled NPT dynamics, use::

    ensemble npt_tspin temp <T_1> <T_2> <pressure_terms> [tperiod <tau_temp>] [pperiod <tau_press>] [mass_factor <value> | mass_factor <element> <value> ...] [seed <value>]

The ``npt_tspin`` options through ``pperiod`` have the same syntax, meaning,
and defaults as ``npt_mttk``. The pressure terms can be ``iso``, ``aniso``,
``tri``, or a supported combination of ``x``, ``y``, ``z``, ``xy``, ``xz``,
and ``yz``. The optional TSPIN pairs must come after all MTTK options.

Parameters
----------

``T_1``, ``T_2``
  Initial and final target temperatures in K. The target is ramped linearly
  during each ``run`` and is shared by the lattice and spin thermostats.

``T_coup``
  Thermostat coupling period in time steps for ``nvt_tspin``. It controls both
  lattice and spin thermostats with ``lattice on``, and only the spin
  thermostat with ``lattice off``. It must be finite and at least ``1``.

``lattice on|off``
  Available only for ``nvt_tspin`` and defaults to ``on``. With ``on``, the
  lattice positions and velocities are integrated and thermostatted by the
  standard Nosé-Hoover chain. With ``off``, GPUMD leaves every atomic
  position and lattice velocity unchanged while continuing to evaluate the
  Spin potential and integrate the spin coordinates. Supplied lattice
  velocities are preserved rather than cleared.

``mass_factor <value>``
  A single positive finite value applies to every element. The code default is
  ``1.0``. A practical starting value for magnetic-dynamics runs is ``0.001``.
  A smaller positive value produces a faster spin response and can require a
  smaller timestep, so check trajectory and temperature stability for the
  system being studied.

``mass_factor <element> <value> ...``
  Sets the coefficient by element name. Every element present in
  ``model.xyz`` must be listed exactly once. Values must be finite and
  non-negative, and at least one element must have a positive value. A value
  of ``0`` is a TSPIN freeze marker: GPUMD excludes those spins from the spin
  thermostat degrees of freedom, sets their spin velocities to zero, and does
  not update their spin coordinates.

``seed <value>``
  Positive integer used to generate spin velocities when ``spin_vel:R:3`` is
  absent. The default is ``12345``. With initialized spin velocities,
  ``nvt_lan_tspin`` still uses the seed for bath noise.

Output
------

Write the propagated state and magnetic force with::

    dump_xyz 100 spin.xyz spin mforce spin_velocity

The extended-XYZ fields are ``spin:R:3``, ``mforce:R:3``, and
``spin_vel:R:3``. Check that the spin temperature remains stable for the
chosen ``mass_factor`` and timestep. With ``lattice on``, also check the
lattice temperature. For ``npt_tspin``, check cell and pressure stability.

Examples
--------

Run fixed-cell spin--lattice dynamics at 300 K::

    ensemble nvt_tspin 300 300 100 mass_factor 0.001 seed 12345

Keep atomic positions and lattice velocities fixed and propagate only the
spin coordinates::

    ensemble nvt_tspin 300 300 100 lattice off mass_factor 0.001 seed 12345

For a Fe--Ge structure, propagate Fe spins with a coefficient of ``0.001``
and keep Ge spins fixed::

    ensemble nvt_tspin 300 300 100 mass_factor Fe 0.001 Ge 0 seed 12345

Run isotropic pressure-controlled spin--lattice dynamics at 300 K and 0 GPa::

    ensemble npt_tspin temp 300 300 iso 0 0 tperiod 100 pperiod 1000 mass_factor 0.001 seed 12345

In these examples, ``mass_factor`` is a spin-mass coefficient. It does not
replace or change the lattice atomic masses.

Notes
-----

TSPIN requires exactly one NEP-spin potential, a positive time step and finite integration
parameters. The Nosé-Hoover ensembles require positive target temperatures. The MTTK restriction
``pperiod >= 200`` also applies to ``npt_tspin``.

For ``npt_tspin``, the MTTK defaults are ``tperiod 100`` and ``pperiod 1000``.

Spin degrees of freedom
^^^^^^^^^^^^^^^^^^^^^^^

Only elements listed in the model's ``spin_type`` have spin degrees of freedom.
Other elements contribute to the geometric environment, but their effective
moments and spin velocities are zero and they are excluded from the spin
thermostat. ``mass_factor <element> 0`` additionally freezes a magnetic
coordinate and excludes it from the thermostat.

State initialization and restart
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each atom must have a ``spin:R:3`` vector. TSPIN propagates the full Cartesian
vector and does not normalize its length.

When ``spin_vel:R:3`` is absent, NVE and a zero initial target start the
spin velocities at zero. With a positive initial temperature, GPUMD generates
them from ``seed`` and rescales each active atom type to ``T_1``.
When ``spin_vel:R:3`` is present, GPUMD uses the supplied values and
sets the velocities of elements with zero mass factor to zero. Initialized spin velocities are reused by later ``run``
commands.
They are also written by ``dump_restart`` and reused when its ``restart.xyz``
is loaded as ``model.xyz``. Thermostat and barostat internal variables are
initialized anew; see :ref:`Spin restart <spin_restart>`.

.. _spin_full_virial:

Pressure coupling in ``npt_tspin``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The MTTK barostat acts on the cell, atomic positions, and lattice momenta while leaving Cartesian spins unchanged.
For a deformation gradient :math:`\mathbf F` applied at fixed spins, the potential virial is
:math:`W_{ij}=-\left.\partial U/\partial F_{ji}\right|_{\mathbf F=\mathbf I}`.
The pressure uses the symmetric part :math:`(\mathbf W+\mathbf W^{\mathsf T})/2` and the lattice kinetic term.
The per-atom ``virial`` and the frame-level ``spin_virial`` in :ref:`dump.xyz <dump_xyz>` retain all nine components.
``npt_tspin`` requires lattice dynamics.
