.. _kw_dump_dipole:
.. index::
   single: dump_dipole (keyword in run.in)

``dump_dipole``
===================

Predict the dipole during MD using a response model independent of the potential driving the simulation.

Syntax
------

.. code::

   dump_dipole <interval> <nep_file>

Parameters
----------

``interval`` is the positive number of MD steps between predictions.

``nep_file`` is a :ref:`NEP model file <nep_txt>` with ``model nep_dipole``.

Output
------

The time step and predicted dipole are written to :ref:`dipole.out <gpumd_dipole_out>`.

Examples
--------

Predict the dipole every 100 steps::

   dump_dipole 100 nep_dipole.txt

Notes
-----

* Repeat this command before each run that needs it.
