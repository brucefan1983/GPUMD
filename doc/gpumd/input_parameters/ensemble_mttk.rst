.. _mttk:
.. _kw_ensemble_mttk:
.. index::
   single: nvt_mttk (keyword in run.in)
   single: npt_mttk (keyword in run.in)
   single: nph_mttk (keyword in run.in)
   single: MTTK integrator

``ensemble`` (MTTK)
=======================

Use :term:`MTTK` for temperature control with :ref:`Nosé-Hoover chains <nose_hoover_chain_thermostat>` [Martyna1992]_, pressure control with a flexible cell [Parrinello1981]_ [Martyna1994]_, or both.

Syntax
------

::

  ensemble nvt_mttk temp <T_1> <T_2> [tperiod <tau_T>]
  ensemble npt_mttk temp <T_1> <T_2> <pressure_control> [tperiod <tau_T>] [pperiod <tau_p>]
  ensemble nph_mttk <pressure_control> [pperiod <tau_p>]

Parameters
----------

Use a fixed :ref:`time step <kw_time_step>`.
Targets vary linearly from their initial to final values.
Give temperatures ``T_1`` and ``T_2`` in K and pressures ``p_1`` and ``p_2`` in GPa.
The thermostat and barostat periods ``tau_T`` and ``tau_p`` default to 100 and 1000 steps, respectively.
``tau_p`` must be at least 200 steps.

For ``pressure_control``, choose a hydrostatic target or specify individual components.

* ``iso <p_1> <p_2>`` scales the cell uniformly. This preserves the shape and is suitable for liquids.
* ``aniso <p_1> <p_2>`` controls the three lengths independently.
* ``tri <p_1> <p_2>`` also controls all three shear components with zero target shear stress.
* ``<component> <p_1> <p_2>`` controls a single normal (``x``, ``y``, ``z``) or shear (``xy``, ``xz``, ``yz``) component.
  Repeat this triplet for each component to control.

Use ``couple`` followed by ``xyz``, ``xy``, ``yz`` or ``xz`` to average the measured normal pressures on the selected axes before applying pressure control.
For example, ``couple xy`` averages the xx and yy pressures. ``iso`` couples all three.
Coupled axes must all be pressure controlled and share the same initial and final target pressures.

Output
------

None.

Examples
--------

Heat a fixed cell from 300 to 1000 K::

  ensemble nvt_mttk temp 300 1000

Apply 5 GPa along x and relax the other two normal pressures to zero::

  ensemble npt_mttk temp 300 300 x 5 5 y 0 0 z 0 0

To keep the other two lengths fixed, omit ``y 0 0 z 0 0``.

Run at 10 GPa without a thermostat::

  ensemble nph_mttk iso 10 10

Notes
-----

None.
