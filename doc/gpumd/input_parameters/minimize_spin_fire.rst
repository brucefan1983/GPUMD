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
  Positive tolerance for the largest magnetic-force norm among all atoms, in eV/muB.
  For fixed magnitudes, only the tangential component of each magnetic force counts.

``maximal_number_of_steps``
  Positive integer limit on the number of iterations.

The four flags below take ``0`` or ``1``.

``variable_magnitude``
  Use ``0`` to relax spin directions at fixed magnitudes. Zero moments remain zero.
  Use ``1`` to relax both directions and magnitudes, allowing moments to grow from zero.

``fixed_atoms``
  Use ``1`` (default) to fix the atoms and cell or ``0`` to relax atomic positions.
  For atomic relaxation, the largest absolute atomic-force component must also be at most ``tolerance`` in eV/Å.

``box_change``
  Use ``0`` (default) to keep the cell fixed or ``1`` to relax it at zero pressure.
  Cell relaxation requires ``fixed_atoms = 0`` and full periodicity.
  The largest absolute active virial-stress component must then be at most ``1e-4 GPa``.

``hydrostatic_strain``
  With ``box_change = 1``, use ``0`` (default) for general deformation or ``1`` for isotropic scaling at fixed cell shape.
  Isotropic relaxation tests only the mean normal stress for convergence.

Output
------

The log reports energy (eV), ``max_mforce`` (eV/muB) and the optimization step ``dt``.
Joint relaxation also reports ``max_force`` (eV/Å) and ``max_stress_GPa``.
Stress affects convergence only when the cell is relaxed.
The final status is ``converged`` when all active criteria are met, ``maximum_steps`` at the iteration limit or ``stalled`` when progress stops.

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

* Atomic velocities and physical spin velocities (``spin_vel``) are preserved.
* Spin-only relaxation includes the active moments of atoms in :ref:`fixed groups <kw_fix>`.
* External fields from :ref:`add_mfield <kw_add_mfield>` apply only during MD runs.
