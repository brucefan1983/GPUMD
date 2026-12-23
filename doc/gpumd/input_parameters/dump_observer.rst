.. _kw_dump_observer:
.. index::
   single: dump_observer (keyword in run.in)

``dump_observer``
=====================

Evaluate one or more NEP models on the same trajectory and write separate thermodynamic and extended XYZ files for each model.
The model specified by :ref:`potential <kw_potential>` drives the dynamics and is included automatically.
List any auxiliary models on the ``dump_observer`` line.

Syntax
------

.. code::

   dump_observer <interval_thermo> <interval_exyz> <has_velocity> <has_force> [<nep2> ...]

Parameters
----------

* ``interval_thermo`` and ``interval_exyz`` are the output intervals in MD steps for the thermodynamic and extended XYZ files, respectively. Each output starts after its first full interval in each run. When both outputs are due, the models are evaluated only once.
* Set ``has_velocity`` and ``has_force`` to 1 to include velocities and forces, respectively, in the extended XYZ files. Set a flag to 0 to omit that quantity.
* ``nep2``, ``nep3``, ... are the optional filenames of up to 27 auxiliary NEP energy models.
  Each must cover the active species. GPUMD matches elements by symbol.

Output
------

Whenever either output is due, GPUMD evaluates every model at the current positions and cell.
With just the main model, it writes :ref:`observer.out <observer_out>` and :ref:`observer.xyz <observer_xyz>`.
With auxiliary models, GPUMD writes the results of the main model to ``observer0.out`` and ``observer0.xyz``.
The auxiliary models are numbered from 1 in the order listed on the ``dump_observer`` line.

The energy, virial and forces in each file are those of the respective potential alone.
The `stress` field in the extended XYZ files holds the pressure tensor in eV/Å³, which adds the kinetic contribution of the velocities to the virial of the respective potential.
The forces exclude those that other keywords add to the atoms, such as `add_force` and `add_efield`.
Evaluating the potentials leaves the molecular dynamics run unchanged.

Examples
--------

Use ``A.txt`` to drive the simulation and evaluate both ``A.txt`` and ``B.txt`` every 100 steps.
Write one extended XYZ frame per model every 1000 steps::

   potential A.txt
   velocity 300
   time_step 1
   ensemble nve
   dump_observer 100 1000 1 1 B.txt
   run 10000

To evaluate only the main model, omit the auxiliary filenames::

   dump_observer 100 1000 1 1

Notes
-----

* Repeat this command before each run that needs it. Each run appends to the output files.
* This command requires one visible GPU and a single NEP energy model as the main potential.
  Spin models, WPE and :ref:`ti_nep <kw_ensemble_ti_nep>` are not supported.
* To drive the dynamics with a sum or average of NEP models, use :ref:`potential_mode <kw_potential_mode>`.
