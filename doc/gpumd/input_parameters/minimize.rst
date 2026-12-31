.. _kw_minimize:
.. index::
   single: minimize (keyword in run.in)

``minimize``
================

Relax the current structure by steepest descent (SD) or the fast inertial relaxation engine (FIRE) [Bitzek2006]_ [Guénolé2020]_.
Subsequent commands use the relaxed positions and cell immediately.

Syntax
------

::

  minimize sd <force_tolerance> <maximal_number_of_steps>
  minimize fire <force_tolerance> <maximal_number_of_steps> [<box_change> [<hydrostatic_strain>]]

Parameters
----------

* ``force_tolerance`` sets the convergence threshold for the largest absolute atomic force component (eV/Å).
* ``maximal_number_of_steps`` is a positive integer limit. SD also stops if all force components are zero or the step size becomes too small.
* For FIRE, set ``box_change`` to ``1`` to relax the cell, or ``0`` (default) to keep it fixed.
  With cell relaxation, ``hydrostatic_strain`` selects general strain (``0``, default) or isotropic scaling (``1``).

Cell relaxation also requires the largest absolute virial stress component (general strain) or the absolute hydrostatic pressure (isotropic scaling) to fall below :math:`10^{-4}` GPa.
Only the virial contributes to this pressure.
FIRE checks these conditions together with the force tolerance at the initial configuration and after every cell update, including the last allowed update.
It stops with an error if the energy, a force component, or a stress component becomes non-finite.

SD requires finite initial energy and forces.
If a trial step produces a non-finite energy or force component, SD rejects the step and reduces the step size.

Output
------

GPUMD prints progress to the console.

Examples
--------

Relax the positions by SD for up to 10,000 steps::

  minimize sd 1.0e-6 10000

Use FIRE to relax both the positions and cell.
To write the optimized structure, follow minimization with a single NVE step at zero time step::

  minimize fire 1.0e-5 1000 1

  ensemble    nve
  time_step   0
  dump_xyz    1 relaxed.xyz
  run         1

This writes the structure without advancing the atomic positions.
Before a subsequent MD run, restore a suitable positive :ref:`time step <kw_time_step>` and specify the :ref:`ensemble <kw_ensemble>` and output commands for that run.

Notes
-----

* Load the :ref:`potential <kw_potential>` first.
* To hold a group fixed, use :ref:`fix <kw_fix>` before ``minimize sd``. Ordinary FIRE ignores fixed groups with either box setting.
* To relax magnetic moments, see :ref:`Spin FIRE <spin_fire_minimize>`.
