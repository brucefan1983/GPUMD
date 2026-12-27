.. _spin_fire_minimize:

``minimize`` (Spin FIRE)
============================

Relax magnetic moments using FIRE minimization, optionally together with atomic
positions and the cell. A Spin potential and ``spin:R:3`` in ``model.xyz`` are
required.

Syntax
------

::

    minimize spin_fire <tolerance> <maximal_number_of_steps> <variable_magnitude> [<fixed_atoms> [<box_change> [<hydrostatic_strain>]]]

Parameters
----------

``tolerance``
  Required finite positive force tolerance. The maximum per-atom magnetic-force
  vector norm must not exceed it, in eV/muB. With fixed spin magnitudes, only
  the tangent component is tested; with variable magnitudes, the full magnetic
  force is tested.

``maximal_number_of_steps``
  Required positive integer iteration budget. Attempts that reset velocities
  or reject nonfinite trial states also count toward this budget.

``variable_magnitude``
  Required integer flag, ``0`` or ``1``. ``0`` preserves each initial spin
  magnitude and optimizes directions; zero moments remain zero. ``1`` allows
  both directions and magnitudes to change, including growth from zero.

``fixed_atoms``
  Integer flag, ``0`` or ``1``; default ``1``. ``1`` fixes atoms and the cell.
  ``0`` enables atomic relaxation. The largest absolute atomic-force component
  must then also be at most ``tolerance``, in eV/angstrom. The same numerical
  tolerance is applied separately in the two force units.

``box_change``
  Integer flag, ``0`` or ``1``; default ``0``. ``1`` enables zero-pressure cell
  relaxation and requires ``fixed_atoms = 0`` and periodic boundaries in all
  three directions. The largest absolute active virial-stress component must
  additionally be at most ``1e-4 GPa``.

``hydrostatic_strain``
  Integer flag, ``0`` or ``1``; default ``0``. ``0`` allows general cell
  deformation. ``1`` allows only isotropic scaling, preserving the cell shape,
  and requires ``box_change = 1``. In this mode, the stress convergence test
  uses the mean normal stress; shear and deviatoric stresses need not vanish.

The optional flags are positional. Supply preceding flags when setting a later
one. The three required parameters have no defaults.

Output
------

The log reports energy (eV), ``max_mforce`` (eV/muB) and the optimization step ``dt``.
Joint relaxation also reports ``max_force`` (eV/Å) and ``max_stress_GPa``.
Stress affects convergence only when the cell is relaxed.

Check the final status and residuals:

* ``converged`` means all active force and stress criteria are satisfied.
* ``maximum_steps`` means the iteration limit was reached. If the residuals are still decreasing, continue with more steps.
* ``stalled`` means progress stopped. Inspect ``stagnation``, the initial configuration and the force precision of the model.

Examples
--------

Relax spin directions at fixed magnitudes and positions::

    minimize spin_fire 1.0e-4 10000 0

Relax moments and positions with isotropic cell scaling::

    minimize spin_fire 1.0e-4 20000 1 0 1 1

Relax moments, atoms and the cell, then save the result::

    potential nep.txt
    minimize spin_fire 1.0e-4 20000 1 0 1
    ensemble nve
    time_step 0
    dump_xyz 1 relaxed.xyz precision double force spin mforce virial
    run 1

Restore a positive :ref:`time step <kw_time_step>` before starting MD.

Notes
-----

* Individual steps may increase the energy. Force convergence identifies a
  stationary point, not necessarily the global minimum or a particular phase.
* Variable-magnitude and joint relaxation require a potential fitted over the
  relevant moments, atomic configurations and cell deformations.
* Atomic velocities and physical spin velocities (``spin_vel``) are preserved.
* Joint relaxation does not support ``fix`` groups. In spin-only mode, ``fix``
  does not select frozen spins.
* External fields from ``add_mfield`` apply to MD runs and do not participate
  in Spin FIRE minimization.
* Ordinary ``minimize fire`` is a lattice-only command for non-Spin potentials.
