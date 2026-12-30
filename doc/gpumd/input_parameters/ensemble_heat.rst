.. _kw_ensemble_heat:
.. _nemd:
.. index::
   single: NEMD method

``ensemble`` (thermal transport)
====================================

Use local heat baths for nonequilibrium molecular dynamics (NEMD).
For thermal transport, we recommend ``heat_lan`` [Li2019]_.

Syntax
------

::

    ensemble heat_nhc <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_nhc_power <T> <T_coup> <power> <label_source> <label_sink>
    ensemble heat_bdp <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_lan <T> <T_coup> <delta_T> <label_source> <label_sink>
    ensemble heat_lan <T> <T_coup> <delta_T> {source_bounds} {sink_bounds}
    ensemble heat_hybrid {<type>} <T> {<T_coup>} <delta_T> {<label>}

Parameters
----------

* For temperature control, ``T`` is the mean of the two target temperatures in K. Use ``T > 0`` and ``abs(delta_T) < T``.
  The source targets ``T + delta_T`` and each sink targets ``T - delta_T``, giving a difference of ``2 * delta_T``.
* ``T_coup`` is the thermostat coupling time in time steps. See :ref:`units and suggested parameters <choice_of_parameters>`.
* ``label_source`` and ``label_sink`` select distinct groups in grouping method 0.
* ``heat_nhc``, ``heat_bdp``, and ``heat_lan`` use :ref:`Nosé-Hoover chain <nose_hoover_chain_thermostat>`, :ref:`Bussi-Donadio-Parrinello <bdp_thermostat>`, and :ref:`Langevin <langevin_thermostat>` thermostats, respectively.

For ``heat_hybrid``, list the source first, followed by one or more sinks.
Give the thermostat types (``nhc`` or ``lan``), coupling times and distinct group labels (grouping method 0) in the same order.

With ``heat_nhc_power``, ``power`` is the positive heating and cooling rate in eV/fs for each entire group.
The source receives energy and the sink loses energy at the specified rate as long as their kinetic energies allow.
The required arguments ``T`` and ``T_coup`` must satisfy ``T > 0`` and ``T_coup >= 1`` but do not control the rate.

For spatial baths, replace each ``heat_lan`` bounds placeholder with six fractional coordinates
``a_min a_max b_min b_max c_min c_max`` along the cell vectors.
Use nonoverlapping regions with :math:`0 \leq s_\mathrm{min} < s_\mathrm{max} \leq 1` on each axis.
Each bath acts on atoms currently in its region, including the lower bound and excluding the upper bound.

Output
------

None.

Examples
--------

In :ref:`model.xyz <model_xyz>`, set the ``pbc`` flag for the transport direction to ``T``.
In grouping method 0, label the slabs from left to right as 0, 1, 3, 2 and 0.
:ref:`Fix <kw_fix>` the atoms in group 0 to form adiabatic walls at both ends.
Apply heat baths at 310 K and 290 K to groups 1 and 2, respectively::

  fix 0
  ensemble heat_lan 300 100 10 1 2

For a Nosé-Hoover chain on group 1 and a Langevin thermostat on group 2, replace the ``ensemble`` line with::

  ensemble heat_hybrid nhc lan 300 100 50 10 1 2

For spatial baths with the outer 10% at each end fixed, use::

  ensemble heat_lan 300 100 10 0.1 0.2 0 1 0 1 0.8 0.9 0 1 0 1

Notes
-----

Use :ref:`compute <kw_compute>` with ``temperature`` for fixed-group temperatures and cumulative bath energies in :ref:`compute.out <compute_out>`.
For spatial temperature profiles, use :ref:`compute_chunk <kw_compute_chunk>`.

For steady-state power :math:`\dot Q`, the conductance per unit area and the apparent conductivity are [Li2019]_

.. math::

   G = \frac{\dot Q}{S\Delta T}, \qquad \kappa(L) = G L.

Here :math:`S` is the cross-sectional area and :math:`L` is the source-to-sink distance.
Use the full bath temperature difference :math:`\Delta T` (``2 * delta_T`` for temperature control).
With ``heat_nhc_power``, measure the steady-state temperature difference between the two groups.
