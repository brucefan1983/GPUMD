.. _kw_ensemble:
.. _ensembles:
.. index::
   single: ensemble (keyword in run.in)
   single: Ensembles

``ensemble`` (overview)
===========================

This keyword selects the integration method for the next :ref:`run <kw_run>`.

Syntax
------

::

  ensemble <method> <parameters>

Parameters
----------

Choose the method for your simulation.

* Classical MD at fixed energy, temperature or pressure — :ref:`standard methods <kw_ensemble_standard>` or :ref:`MTTK <kw_ensemble_mttk>`.
  Use ``nph_mttk`` for pressure control without a thermostat.
* Heat flow and electron coupling — :ref:`local heat baths <kw_ensemble_heat>` or the :ref:`two-temperature model <kw_ensemble_ttm>`.
* Nuclear quantum effects — :ref:`quantum thermal bath <kw_ensemble_qtb>` or :ref:`path integrals <kw_ensemble_pimd>`.
* Spin dynamics — :ref:`TSPIN <kw_ensemble_tspin>`, :ref:`SIB <kw_ensemble_sib>` or :ref:`GLSD <kw_ensemble_glsd>`.
* Shock waves — :ref:`MSST <kw_ensemble_msst>`, :ref:`NPHug <kw_ensemble_nphug>` or :ref:`moving walls <kw_ensemble_shock_nemd>`.
* Free energies — :ref:`fixed coupling <kw_ensemble_ti>`, switching to a :ref:`harmonic <kw_ensemble_ti_spring>` or :ref:`liquid <kw_ensemble_ti_liquid>` reference, :ref:`switching between models <kw_ensemble_ti_nep>`, :ref:`pressure paths <kw_ensemble_ti_as>` or :ref:`temperature paths <kw_ensemble_ti_rs>`.

.. _choice_of_parameters:

Units and suggested parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Temperature and pressure targets are in K and GPa.
Set the initial velocities in ``model.xyz`` or with :ref:`velocity <kw_velocity>`.
Use equal initial and final targets to keep a target constant during a run.

For the :ref:`standard integrators <kw_ensemble_standard>` and :ref:`local heat baths <kw_ensemble_heat>`, express coupling times in time steps:

* ``T_coup`` = :math:`\tau_T/\Delta t` for the thermostat. Start with ``100``.
* ``p_coup`` = :math:`\tau_p/\Delta t` for the barostat. Start with ``1000``.

Both must be at least ``1``. Larger values give weaker coupling.

Output
------

None.

Examples
--------

::

  ensemble nvt_bdp 300 300 100

Notes
-----

Specify exactly one ``ensemble`` command before each :ref:`run <kw_run>`.
The integrator is initialized for that run, and any temperature or pressure ramp is defined over that run.
