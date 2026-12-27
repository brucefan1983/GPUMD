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

TSPIN evolves Cartesian spin vectors with variable magnitude and a spin mass.
Supply one NEP-spin potential, a ``spin:R:3`` vector for every atom in :ref:`model.xyz <model_xyz>`, and a positive time step.
Only elements in the model's ``spin_type`` have spin degrees of freedom.

Syntax
------

::

  ensemble nve_tspin [options]
  ensemble nvt_lan_tspin <T_1> <T_2> <T_coup> [options]
  ensemble nvt_tspin <T_1> <T_2> <T_coup> [lattice on|off] [options]
  ensemble npt_tspin temp <T_1> <T_2> <pressure_control> [tperiod <tau_T>] [pperiod <tau_p>] [options]

Append the desired options on the same line::

  [mass_factor <value> | mass_factor <element> <value> ...] [seed <value>]

Parameters
----------

* ``nve_tspin`` propagates atoms and spins without a thermostat.
* ``nvt_lan_tspin`` uses independent Langevin baths for lattice and spin velocities.
  The lattice center-of-mass velocity is removed unless a nonempty group is fixed.
* ``nvt_tspin`` uses separate Nosé-Hoover chains for spins and lattice.
  With ``lattice off``, only the spins evolve. Atomic positions and velocities remain unchanged. The default is ``on``.
* ``npt_tspin`` uses a spin Nosé-Hoover chain and :ref:`MTTK lattice controls <kw_ensemble_mttk>`.
  Follow the MTTK syntax and period limits, placing all TSPIN options last.

Both baths follow the same linear ramp from ``T_1`` to ``T_2`` in K.
Use positive targets for Nosé-Hoover chains. Langevin also accepts zero.
For either NVT method, ``T_coup`` is the thermostat period in steps (at least 1).

``mass_factor``
  The spin mass is the atomic mass times this factor. A single positive value applies to all elements (default 1).
  A practical starting point is 0.001. Smaller factors speed up spin response and may require a smaller time step.
  Alternatively, list every element in ``model.xyz`` exactly once with a nonnegative factor.
  A zero factor freezes the spin, sets its velocity to zero and excludes it from the thermostat.
  Keep at least one active element with a positive factor.

``seed``
  Positive integer (default 12345) for initial spin velocities and, in ``nvt_lan_tspin``, bath noise.
  GPUMD reuses initialized spin velocities from earlier runs or ``spin_vel:R:3``.
  Otherwise they start at zero for NVE or zero initial temperature.
  For positive initial temperatures, GPUMD generates velocities and rescales each active species to ``T_1``.

Output
------

Record spins, magnetic forces and spin velocities (``spin``, ``mforce`` and ``spin_vel`` in the file) with::

  dump_xyz 100 spin.xyz spin mforce spin_velocity

For continuation, see :ref:`spin_restart`.

Examples
--------

Propagate only spins at 300 K::

  ensemble nvt_tspin 300 300 100 lattice off mass_factor 0.001

Evolve the lattice and Fe spins while keeping Ge spins fixed::

  ensemble nvt_tspin 300 300 100 mass_factor Fe 0.001 Ge 0

Control pressure isotropically at 0 GPa::

  ensemble npt_tspin temp 300 300 iso 0 0 mass_factor 0.001

Notes
-----

Check spin and lattice temperature stability when choosing the mass factor and time step.
In NVE, add the spin kinetic energy :math:`\sum_i m_i f_i |\dot{\boldsymbol S}_i|^2/2` to the potential and lattice kinetic energies from :ref:`thermo.out <thermo_out>`.
Here :math:`m_i` is the atomic mass in Da and :math:`f_i` the mass factor.
Multiply spin velocities from ``dump_xyz`` by 10.18051 before evaluating the formula in eV.

.. _spin_full_virial:

Pressure coupling in ``npt_tspin``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The MTTK barostat acts on the cell, atomic positions, and lattice momenta while leaving Cartesian spins unchanged.
For a deformation gradient :math:`\mathbf F` applied at fixed spins, the potential virial is
:math:`W_{ij}=-\left.\partial U/\partial F_{ji}\right|_{\mathbf F=\mathbf I}`.
The pressure uses the symmetric part :math:`(\mathbf W+\mathbf W^{\mathsf T})/2` and the lattice kinetic term.
The per-atom ``virial`` and the frame-level ``spin_virial`` in :ref:`dump.xyz <dump_xyz>` retain all nine components.
