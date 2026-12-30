.. _kw_ensemble_ti_as:

``ensemble`` (TI_AS)
========================

Calculate the Gibbs free energy along an isotherm by adiabatic switching [Cajahuaringa2022]_.

Syntax
------

::

  ensemble ti_as temp <T> <mode> <P_1> <P_2> [tperiod <tau_T>] [pperiod <tau_p>] [tequil <E> tswitch <S>]

Parameters
----------

* Set a positive temperature ``T`` in K and the initial and final pressures in GPa. The pressure can increase or decrease.
* Choose ``iso``, ``aniso`` or ``tri`` as in :ref:`MTTK <kw_ensemble_mttk>`.
  The positive thermostat and barostat periods default to 100 and 1000 steps.
* Use a fixed :ref:`time step <kw_time_step>` and the :ref:`switching schedule <ti_switching_schedule>`.

.. _ti_as_output:

Output
------

Each run overwrites ``ti_as.csv``. After the header ``p,V``, the forward and backward paths each occupy ``tswitch`` rows including both endpoints.
The columns give target pressure in eV/Å³ and volume in Å³/atom.

Reverse the backward rows and average the two volumes at each pressure.
Starting with a reference :math:`G_1` at the initial pressure and temperature, integrate the mean volume per atom to get the Gibbs free energy in eV/atom.

.. math::

   G(P) = G_1 + \int_{P_1}^{P} \bar V(P')\,dP'.

Use the pressure units in the CSV file for this integral.

Examples
--------

Switch from 10 to 30 GPa and back at 300 K::

  ensemble ti_as temp 300 aniso 10 30 tswitch 10000 tequil 1000
  run 22000

Notes
-----

The ``G`` field in ``ti_spring.yaml`` or ``ti_liquid.yaml`` can supply the reference for the same initial state.
