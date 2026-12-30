.. _kw_ensemble_ti_spring:

``ensemble`` (TI_Spring)
============================

Calculate the free energy of a solid by switching between its interatomic potential and an Einstein crystal at fixed volume [Freitas2016]_.

Syntax
------

::

  ensemble ti_spring temp <T> [tperiod <tau_T>] [tequil <E> tswitch <S>] [press <P>] [spring <element> <k> ...]

Parameters
----------

* Use a positive temperature ``T`` in K and a positive thermostat period ``tau_T`` in steps (default 100).
* Supply ``press`` in GPa (default 0) at the equilibrated volume to calculate the Gibbs free energy. It does not change the dynamics.
* Put ``spring`` last and specify a positive spring constant in eV/Å² for each element.
  Omit ``spring`` to estimate the constants from atomic mean square displacements during initial equilibration. This requires ``tequil > 0``.

.. _ti_switching_schedule:

Switching schedule
^^^^^^^^^^^^^^^^^^

For ``ti_spring``, ``ti_liquid``, ``ti_nep``, ``ti_as`` and ``ti_rs``, specify both ``tequil`` and ``tswitch`` or omit both.

* ``tequil`` is the number of equilibration steps at each endpoint (integer, at least 0).
* ``tswitch`` is the number of switching steps in each direction (integer, at least 2).
* For a run of ``N`` steps, the defaults are ``floor(0.1 * N)`` and ``floor(0.4 * N)``, respectively. The same lower bounds apply.

The system equilibrates, switches forward, equilibrates at the other endpoint and switches back.
Allow at least ``2 * (tequil + tswitch)`` steps.

.. _ti_spring_output:

Output
------

Each run overwrites two files.

* ``ti_spring.csv`` records ``lambda,dlambda,pe,espring`` during switching.
  The columns give the coupling, its derivative per step and the original and reference potential energies in eV/atom.
* ``ti_spring.yaml`` gives the Helmholtz and Gibbs free energies ``F`` and ``G`` in eV/atom, temperature ``T`` in K, pressure ``P`` in eV/Å³ and volume ``V`` in Å³/atom, plus the reference free energy and free energy difference.

Examples
--------

Switch in 4000 steps each way with explicit spring constants::

  ensemble ti_spring temp 300 tequil 1000 tswitch 4000 spring Si 6 O 5
  run 10000

Notes
-----

None.
