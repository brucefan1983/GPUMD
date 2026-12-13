.. _kw_potential_mode:
.. index::
   single: potential_mode (keyword in run.in)

``potential_mode``
==================

Combine the energies, forces and virials of several NEP models for the same system.

Syntax
------

::

   potential_mode <mode>

Specify this command once after all :ref:`potential <kw_potential>` commands and before the first calculation with the models.
It is required for two or more models and invalid for a single model.
The selected mode applies to :ref:`minimization <kw_minimize>` and all subsequent :ref:`runs <kw_run>`.

Parameters
----------

* ``sum`` adds the contributions of all models. It requires short-range, temperature-independent NEP energy models without DFT-D3.
* ``average`` takes the arithmetic mean of the contributions. It also supports qNEP models.
  When the first potential is a qNEP model, GPUMD uses its atomic charges and Born effective charges without averaging them.

All models must have the same elements in the same order after NEP compaction.
External forces such as those from :ref:`add_force <kw_add_force>` are added once to the combined force.

Output
------

Use :ref:`dump_thermo <kw_dump_thermo>` and :ref:`dump_xyz <kw_dump_xyz>` to write the thermodynamic and per-atom quantities of the simulation.

Examples
--------

Run MD with the average of two NEP models::

   potential A.txt
   potential B.txt
   potential_mode average
   velocity 300
   time_step 1
   ensemble nve
   dump_thermo 100
   dump_xyz 1000 trajectory.xyz velocity force
   run 10000

To add two contributions to the potential energy, use::

   potential A.txt
   potential B.txt
   potential_mode sum

Notes
-----

This command is incompatible with :ref:`active <kw_active>`, :ref:`dump_observer <kw_dump_observer>`, :ref:`mc <kw_mc>` and :ref:`ti_nep <kw_ensemble_ti_nep>`.
Spin models and WPE are not supported.
