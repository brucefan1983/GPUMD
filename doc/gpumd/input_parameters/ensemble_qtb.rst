.. _kw_ensemble_qtb:
.. index::
   single: nvt_qtb (keyword in run.in)
   single: npt_qtb (keyword in run.in)
   single: Quantum Thermal Bath

``ensemble`` (QTB)
======================

The quantum thermal bath (QTB) approximates nuclear quantum effects using Langevin dynamics with colored noise [Dammak2009]_.
``npt_qtb`` adds an :ref:`MTTK barostat <mttk>` [Martyna1994]_.

Syntax
------

::

  ensemble nvt_qtb <T_1> <T_2> <T_coup> [f_max <value>] [N_f <value>]
  ensemble npt_qtb <direction> <p_1> <p_2> temp <T_1> <T_2> [tperiod <tau_T>] [pperiod <tau_p>] [f_max <value>] [N_f <value>]

Parameters
----------

Use a fixed :ref:`time step <kw_time_step>`.
The target temperature varies linearly between positive ``T_1`` and ``T_2`` in K.

* For ``nvt_qtb``, specify ``T_coup`` in steps (at least 1).
  For ``npt_qtb``, ``tperiod`` sets the corresponding positive period (default 100 steps).
  A period of :math:`n` steps gives friction :math:`\gamma=1/(n\Delta t)`.
* For ``npt_qtb``, use ``iso``, ``aniso`` or ``tri``, or specify individual normal components ``x``, ``y`` and ``z``.
  Give each direction its own initial and final pressures in GPa.
  The barostat period ``pperiod`` defaults to 1000 steps and must be at least 200.
* ``f_max`` sets the filter cutoff in ps\ :sup:`-1` (default 200). Choose a value above the highest phonon frequency.
* ``N_f`` is a positive integer (default 100). The filter uses ``2 * N_f`` points.

Output
------

None.

Examples
--------

Apply a custom filter at fixed volume::

  ensemble nvt_qtb 300 300 100 f_max 150 N_f 200

Use isotropic pressure control and default coupling periods::

  ensemble npt_qtb iso 0 0 temp 300 300

Notes
-----

The kinetic temperature in :ref:`thermo.out <thermo_out>` can exceed the target because the noise spectrum includes zero-point energy.

.. only:: html

   .. rubric:: References

.. [Dammak2009] H\. Dammak, Y. Chalopin, M. Laroche, M. Hayoun, and J.-J. Greffet, *Quantum Thermal Bath for Molecular Dynamics Simulation*, Phys. Rev. Lett. **103**, 190601 (2009).
