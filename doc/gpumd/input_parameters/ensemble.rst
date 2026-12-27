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

For conventional classical MD, the main choices are:

* ``nve``: dynamics without a thermostat or barostat.
* ``nvt_*``: temperature control at fixed cell.
* ``npt_*``: temperature and pressure control, allowing the cell to change.
* ``nph_mttk``: pressure control without a thermostat.

The available methods, including specialized integrators, are described on the following pages:

* :ref:`"standard" ensembles <kw_ensemble_standard>`
* :ref:`MTTK integrators <kw_ensemble_mttk>`
* :ref:`TSPIN integrators for Spin potentials <kw_ensemble_tspin>`
* :ref:`SIB integrators for Spin potentials <kw_ensemble_sib>`
* :ref:`GLSD variable-magnitude dynamics <kw_ensemble_glsd>`
* :ref:`local heat-source and heat-sink thermostats <kw_ensemble_heat>`
* :ref:`two-temperature-model integrators <kw_ensemble_ttm>`
* :ref:`quantum thermal bath integrators <kw_ensemble_qtb>`
* :ref:`integrators for path integral molecular dynamics simulations <kw_ensemble_pimd>`
* :ref:`MSST integrator for simulating compressive shock wave <kw_ensemble_msst>`
* :ref:`NPHug integrator for simulating compressive shock wave <kw_ensemble_nphug>`
* :ref:`NEMD for simulating compressive shock wave <kw_ensemble_shock_nemd>`
* Thermodynamic integration and switching: :ref:`TI <kw_ensemble_ti>`, :ref:`TI_Spring <kw_ensemble_ti_spring>`, :ref:`TI_AS <kw_ensemble_ti_as>`, :ref:`TI_RS <kw_ensemble_ti_rs>`, :ref:`TI_Liquid <kw_ensemble_ti_liquid>`, and :ref:`TI_NEP <kw_ensemble_ti_nep>`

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
