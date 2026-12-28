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

For two or more models, specify ``potential_mode`` once after the last :ref:`potential <kw_potential>` command and before the first calculation.
The selected mode applies to :ref:`minimization <kw_minimize>` and all subsequent :ref:`runs <kw_run>`.

Parameters
----------

* ``sum`` adds the contributions of all models. It requires short-range, temperature-independent NEP energy models without DFT-D3.
* ``average`` takes the arithmetic mean of the contributions. It also supports qNEP models.
  When the first potential is a qNEP model, GPUMD uses its atomic charges and Born effective charges without averaging them.

All models must list the active elements in the same order.

Output
------

Use :ref:`dump_thermo <kw_dump_thermo>` and :ref:`dump_xyz <kw_dump_xyz>` to write the thermodynamic and per-atom quantities of the simulation.

Examples
--------

Average two NEP models::

   potential A.txt
   potential B.txt
   potential_mode average

For additive contributions, replace the last line with ``potential_mode sum``.

Notes
-----

External forces such as those from :ref:`add_force <kw_add_force>` are added once to the combined force.
