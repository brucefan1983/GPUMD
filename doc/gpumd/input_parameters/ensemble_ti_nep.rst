.. _kw_ensemble_ti_nep:

``ensemble`` (TI_NEP)
=========================

Calculate the Helmholtz free energy difference between two :term:`NEP` models by switching at fixed temperature and volume [Freitas2016]_.

Syntax
------

::

  ensemble ti_nep nep2 <filename> temp <T> [tperiod <tau_T>] [tequil <E> tswitch <S>]

Parameters
----------

* Supply NEP1 with a single :ref:`potential <kw_potential>` command and NEP2 with ``nep2`` for this run.
  Both must cover all active species. Elements are matched by symbol.
* Set ``T`` in K (nonnegative) and the Langevin thermostat period ``tau_T`` in steps (positive, default 100).
  A temperature-dependent NEP1 uses ``T``. NEP2 must be temperature independent.
* Use the :ref:`switching schedule <ti_switching_schedule>`. The potential
  :math:`(1-\lambda)U_1 + \lambda U_2` switches from NEP1 to NEP2 and back.

Use one visible GPU. This method is incompatible with Spin models, WPE, ``active``, :ref:`dump_observer <kw_dump_observer>` and ``mc``.

Output
------

Each run overwrites two files.

* ``ti_nep.csv`` records ``lambda,dlambda,pe,pe_nep2`` during switching.
  The last two columns give the NEP1 and NEP2 energies in eV/atom.
  :ref:`dump_thermo <kw_dump_thermo>` reports the NEP1 potential energy and pressure throughout.
* ``ti_nep.yaml`` gives ``F_diff`` (:math:`F_{\rm NEP1}-F_{\rm NEP2}` in eV/atom) and ``T`` (K).

Examples
--------

::

  potential nep1.txt
  velocity 300
  ensemble ti_nep nep2 nep2.txt temp 300 tequil 10000 tswitch 40000
  run 100000

Notes
-----

For two charge states of a point defect [Hainer2025]_ or two polaronic states [Berger2026]_, supply the original and relabeled models in the order required by the sign of ``F_diff``.
This difference is one contribution to the defect formation free energy.
