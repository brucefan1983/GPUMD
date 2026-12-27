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
* ``threshold`` is the non-negative force uncertainty threshold :math:`\delta` in eV/Å.
* ``nep2``, ``nep3``, ... are the filenames of 1 to 26 auxiliary NEP energy models.
  Each must cover the active species. GPUMD matches elements by symbol.

Output
------

Each check appends the time and uncertainty to :ref:`active.out <active_out>`.
GPUMD appends the structure to :ref:`active.xyz <active_xyz>` if :math:`\sigma_f > \delta` or any atomic uncertainty is NaN.
The check leaves the trajectory unchanged.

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
* Inspect selected structures for unphysical configurations before adding them to the training set.

Uncertainty
^^^^^^^^^^^

For :math:`M` models, the uncertainty is the largest root-mean-square deviation from the mean force vector on any atom:

.. math::

   \sigma_f = \max_i \sqrt{\frac{1}{M} \sum_{m=1}^M
       \left|\boldsymbol F_i^{(m)}-\overline{\boldsymbol F}_i\right|^2}.

Here :math:`\boldsymbol F_i^{(m)}` is the force on atom :math:`i` from model :math:`m`.
