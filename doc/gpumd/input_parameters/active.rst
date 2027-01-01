.. _kw_active:
.. index::
   single: active (keyword in run.in)

``active``
=====================

Select structures for active learning using the force uncertainty of a committee of NEP models.
The model specified by :ref:`potential <kw_potential>` drives the dynamics and is automatically included in the committee.
The auxiliary models listed on the ``active`` line contribute only to the uncertainty estimate.

Syntax
------

.. code::

   active <interval> <has_velocity> <has_force> <has_uncertainty> <threshold> <nep2> [<nep3> ...]

Parameters
----------

* ``interval`` is the number of MD steps between uncertainty checks.
* Set ``has_velocity``, ``has_force`` and ``has_uncertainty`` to 1 to include velocities, forces and per-atom uncertainties, respectively, in ``active.xyz``. Set a flag to 0 to omit that quantity.
* ``threshold`` is the force uncertainty threshold :math:`\delta` in eV/Å.
* ``nep2``, ``nep3``, ... are the filenames of one or more auxiliary NEP energy models.
  Each must cover the active species. GPUMD matches elements by symbol.

.. _active_out:
.. _active_xyz:

Output
------

.. index::
   single: active.out (output file)
   single: active.xyz (output file)

Each check appends the simulation time (fs) and force uncertainty :math:`\sigma_f` (eV/Å) to ``active.out``.
Nonfinite model forces give a NaN uncertainty.

If :math:`\sigma_f > \delta` or any atomic uncertainty is NaN, GPUMD appends an extended XYZ frame to ``active.xyz``.

* The header gives ``Time`` (fs), ``pbc``, ``uncertainty`` (eV/Å), ``Lattice`` (Å), ``energy`` and ``virial`` (eV) and the pressure tensor ``stress`` (eV/Å³).
* Each atom line gives the species and position (Å), optionally followed by velocity (Å/fs), force (eV/Å) and atomic uncertainty (eV/Å).

Energy, virial and forces come from the main model alone, excluding external forces.
Pressure includes the kinetic contribution.

Examples
--------

Check a committee of five models every ten steps and save structures with a force uncertainty above 0.01 eV/Å::

   potential nep0
   velocity 300
   time_step 1
   ensemble nve
   active 10 1 1 1 0.01 nep1 nep2 nep3 nep4
   run 10000

Notes
-----

* You can use a different set of auxiliary models for :ref:`dump_observer <kw_dump_observer>` in the same run.
* Use a single NEP energy model as the main potential.

Uncertainty
^^^^^^^^^^^

For :math:`M` models, the uncertainty is the largest root-mean-square deviation from the mean force vector on any atom:

.. math::

   \sigma_f = \max_i \sqrt{\frac{1}{M} \sum_{m=1}^M
       \left|\boldsymbol F_i^{(m)}-\overline{\boldsymbol F}_i\right|^2}.

Here :math:`\boldsymbol F_i^{(m)}` is the force on atom :math:`i` from model :math:`m`.
