.. _kw_ensemble_ti_rs:

``ensemble`` (TI_RS)
========================

Calculate the Gibbs free energy along an isobar by reversible scaling [Koning2001]_, [Freitas2016]_.

Syntax
------

::

  ensemble ti_rs temp <T_1> <T_2> <mode> <P> [tperiod <tau_T>] [pperiod <tau_p>] [tequil <E> tswitch <S>]

Parameters
----------

* Set positive initial and final physical temperatures in K and the physical pressure in GPa.
  The thermostat stays at :math:`T_1` while :math:`\lambda` varies from 1 to :math:`T_1/T_2` and back. The physical temperature is :math:`T_1/\lambda`.
* Choose ``iso``, ``aniso`` or ``tri`` as in :ref:`MTTK <kw_ensemble_mttk>`.
  The positive thermostat and barostat periods default to 100 and 1000 steps.
* Use a fixed :ref:`time step <kw_time_step>` and the :ref:`switching schedule <ti_switching_schedule>`.

.. _ti_rs_output:

Output
------

Each run overwrites ``ti_rs.csv``.
After the header, the forward and backward paths each occupy ``tswitch`` rows including both endpoints.
The columns are ``lambda``, its derivative per step ``dlambda`` and ``enthalpy`` (unscaled potential energy plus physical pressure times volume, per atom, in eV/atom).

Reverse the backward rows and average ``enthalpy`` at each :math:`\lambda` to obtain :math:`\bar H`.
Starting with a reference :math:`G_1` at :math:`T_1` and the same pressure, calculate the Gibbs free energy in eV/atom using :math:`k_{\rm B}` in eV/K.

.. math::

   G(T_1/\lambda) =
   \frac{G_1 + \tfrac{3}{2} k_{\rm B} T_1\ln\lambda +
   \int_1^\lambda \bar H(\lambda')\,d\lambda'}{\lambda}.

Examples
--------

Switch from 300 to 3000 K and back at 10 GPa::

  ensemble ti_rs temp 300 3000 aniso 10 tswitch 10000 tequil 1000
  run 22000

Notes
-----

The ``G`` field in ``ti_spring.yaml`` or ``ti_liquid.yaml`` can supply the reference for the same initial state.
