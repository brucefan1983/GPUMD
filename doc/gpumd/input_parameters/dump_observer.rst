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

* ``interval_thermo`` and ``interval_exyz`` are the output intervals in MD steps for the thermodynamic and extended XYZ files, respectively.
* Set ``has_velocity`` and ``has_force`` to 1 to include velocities and forces, respectively, in the extended XYZ files. Set a flag to 0 to omit that quantity.
* ``nep2``, ``nep3``, ... are optional filenames of auxiliary NEP energy models.
  Each must cover the active species. GPUMD matches elements by symbol.

.. _observer_out:
.. _observer_xyz:

Output
------

.. index::
   single: observer.out (output file)
   single: observer.xyz (output file)

Whenever either output is due, GPUMD evaluates every model at the current positions and cell.
GPUMD appends results to two files per model.

* ``observer.out`` contains the 18 columns of :ref:`thermo.out <thermo_out>` without a ``#`` header.
  For PIMD, temperature and kinetic energy use centroid velocities, and potential energy and pressure are evaluated at the centroid.
* ``observer.xyz`` contains extended XYZ frames with positions and optional velocities and forces.
  Energy, virial and forces come from the corresponding model alone, excluding external forces.
  The pressure tensor ``stress`` (eV/Å³) includes the kinetic contribution.

With auxiliary models, the main model's files are named ``observer0.out`` and ``observer0.xyz``.
The auxiliary models are numbered from 1 in the order listed on the ``dump_observer`` line.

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

* Use a single NEP energy model as the main potential.
* To drive the dynamics with a sum or average of NEP models, use :ref:`potential_mode <kw_potential_mode>`.
