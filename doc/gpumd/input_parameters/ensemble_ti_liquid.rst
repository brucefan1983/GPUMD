.. _kw_ensemble_ti_liquid:

``ensemble`` (TI_Liquid)
============================

Calculate the free energy of a liquid by switching to a Uhlenbeck-Ford (UF) reference at fixed volume [Leite2016]_, [Leite2019]_, [Menon2021]_.

Syntax
------

::

  ensemble ti_liquid temp <T> [tperiod <tau_T>] [tequil <E> tswitch <S>] [press <P>] [sigmasqrd <value>] [p <value>]

Parameters
----------

* Use a positive temperature ``T`` in K and a positive thermostat period ``tau_T`` in steps (default 100).
* Follow the :ref:`switching schedule <ti_switching_schedule>` for ``tequil`` and ``tswitch``.
* Set ``press`` in GPa (default 0) for the Gibbs free energy calculation only.
* ``sigmasqrd`` sets :math:`\sigma^2` in Å² (default 1).
  For volume per atom :math:`v`, choose :math:`\sigma>0` so that :math:`x_\mathrm{UF}=(\pi\sigma^2)^{3/2}/(2v)\le 4`.
  Each periodic box thickness must exceed :math:`8\sigma`.
* Choose ``p`` from 1 (default), 25, 50, 75 and 100.

.. _ti_liquid_output:

Output
------

Each run overwrites ``ti_liquid.csv`` and ``ti_liquid.yaml``.
The CSV columns are ``lambda,dlambda,pe,eUF``, with both potential energies in eV/atom.
As for :ref:`ti_spring <kw_ensemble_ti_spring>`, the YAML file gives ``F`` and ``G`` in eV/atom, ``T`` in K, ``P`` in eV/Å³ and ``V`` in Å³/atom.

Examples
--------

::

  ensemble ti_liquid temp 1000 tequil 1000 tswitch 4000 sigmasqrd 2 p 100
  run 10000

Notes
-----

None.
