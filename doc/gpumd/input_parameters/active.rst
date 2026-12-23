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

* ``interval`` is the number of MD steps between uncertainty checks. The first check takes place after ``interval`` completed steps in each run.
* Set ``has_velocity``, ``has_force`` and ``has_uncertainty`` to 1 to include velocities, forces and per-atom uncertainties, respectively, in ``active.xyz``. Set a flag to 0 to omit that quantity.
* ``threshold`` is the non-negative force uncertainty threshold :math:`\delta` in eV/Å.
* ``nep2``, ``nep3``, ... are the filenames of 1 to 26 auxiliary NEP energy models.
  Each must cover the active species. GPUMD matches elements by symbol.

Output
------

If the uncertainty exceeds the specified threshold, :math:`\sigma_f>\delta`, for a structure in a step of a molecular dynamics simulation, then that structure is appended to the file `active.xyz` in the `extended XYZ format <https://github.com/libAtoms/extxyz>`_.
Additionally, the simulation time :math:`t` and :math:`\sigma_f` are written to the file `active.out` whether or not :math:`\sigma_f>\delta`.
A model with forces that are not finite gives a NaN uncertainty.
If the uncertainty of any atom is NaN, :math:`\sigma_f` is NaN and the structure is appended to `active.xyz`.
The energy, virial and forces in `active.xyz` are those of the main potential alone.
The `stress` field holds the pressure tensor in eV/Å³, which adds the kinetic contribution of the velocities to the virial of the main potential.
The forces exclude those that other keywords add to the atoms, such as `add_force` and `add_efield`.
Checking the uncertainty leaves the trajectory of the molecular dynamics run unchanged.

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

* Repeat this command before each run that needs it. You can use a different set of auxiliary models for :ref:`dump_observer <kw_dump_observer>` in the same run.
* This command requires one visible GPU and a single NEP energy model as the main potential.
  Spin models, WPE and :ref:`ti_nep <kw_ensemble_ti_nep>` are not supported.
* If the system has exploded, unphysical structures may be saved since no upper bound is set on the uncertainty :math:`\sigma_f`.
  Ensure that the resulting structures in `active.xyz` are physical.

Uncertainty
^^^^^^^^^^^

The uncertainty :math:`\sigma_f` is estimated as the maximum over the atoms :math:`i` of the standard deviation of the force over the :math:`M` models,

.. math::
        \sigma_f = \textrm{max}_i \sqrt{ \sigma_{i,x}^2 + \sigma_{i, y}^2 + \sigma_{i, z}^2  },

where

.. math::
        \sigma_{i,k}^2 = \frac{1}{M} \sum_{m=1}^{M} \left( F_{i,k}^{(m)} - \bar{F}_{i,k} \right)^2

is the variance of the :math:`k` Cartesian component of the force on atom :math:`i`.
Here, :math:`F_{i,k}^{(m)}` is that component for model :math:`m`, and :math:`\bar{F}_{i,k}` is its mean over the models.
