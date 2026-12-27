.. _kw_ensemble_heat:
.. _nemd:
.. index::
   single: NEMD method

``ensemble`` (thermal transport)
====================================

Use two local heat baths for nonequilibrium molecular dynamics (NEMD).
For thermal transport, we recommend ``heat_lan`` [Li2019]_.

Syntax
------

::

    ensemble heat_nhc <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_nhc_power <T> <T_coup> <power> <label_source> <label_sink>
    ensemble heat_bdp <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_lan <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_lan <T> <T_coup> <delta_T> {source_bounds} {sink_bounds}

Parameters
----------

* For temperature control, ``T`` is the mean of the two target temperatures in K. Use ``T > 0`` and ``abs(delta_T) < T``.
  The source and sink targets are ``T + delta_T`` and ``T - delta_T``, so their difference is ``2 * delta_T``.
* ``T_coup`` is the thermostat coupling time in time steps. See :ref:`units and suggested parameters <choice_of_parameters>`.
* ``label_source`` and ``label_sink`` select distinct groups in grouping method 0.
* ``heat_nhc``, ``heat_bdp``, and ``heat_lan`` use :ref:`Nosé-Hoover chain <nose_hoover_chain_thermostat>`, :ref:`Bussi-Donadio-Parrinello <bdp_thermostat>`, and :ref:`Langevin <langevin_thermostat>` thermostats, respectively.

With ``heat_nhc_power``, ``power`` is the positive heating and cooling rate in eV/fs for each entire group.
The source receives energy and the sink loses energy at the specified rate as long as their kinetic energies allow.
The required arguments ``T`` and ``T_coup`` must satisfy ``T > 0`` and ``T_coup >= 1`` but do not control the rate.

The last form of ``heat_lan`` selects spatial regions instead of fixed atom groups.
Each brace-enclosed placeholder represents six numbers, entered without braces:
``a_min a_max b_min b_max c_min c_max``.
They are fractional-coordinate bounds along the three cell vectors.
Each pair must satisfy :math:`0 \leq s_\mathrm{min} < s_\mathrm{max} \leq 1`, and the source and sink regions must not overlap.
The lower bounds are included and the upper bounds are excluded.
Region membership is determined from the current atomic positions during integration, so atoms can enter and leave the heat baths.

Output
------

None.

Examples
--------

Apply source and sink targets of 310 K and 290 K to groups 0 and 1::

    ensemble heat_lan 300 100 10 0 1

Apply Langevin heat baths to two spatial slabs::

  ensemble heat_lan 300 100 10 0 0.1 0 1 0 1 0.5 0.6 0 1 0 1

This places the 310 K source at :math:`0 \leq s_a < 0.1` and the 290 K sink at :math:`0.5 \leq s_a < 0.6`, spanning the full cell along the other two fractional coordinates.

Notes
-----

Use :ref:`compute <kw_compute>` with ``temperature`` to record the temperature profile and bath energies in :ref:`compute.out <compute_out>`.
For a path carrying power :math:`\dot Q`, the conductance per unit area and the apparent conductivity are [Li2019]_

.. math::

   G = \frac{\dot Q}{S\Delta T}, \qquad \kappa(L) = G L.

Here :math:`S` is the cross-sectional area and :math:`L` is the source-to-sink distance along the path.
For two equivalent paths in a periodic cell, each carries half the total steady-state power.
Use the full bath temperature difference :math:`\Delta T` (``2 * delta_T`` for temperature control).
With ``heat_nhc_power``, measure the steady-state temperature difference between the two groups.
