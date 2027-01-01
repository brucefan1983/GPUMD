.. _kw_velocity:
.. index::
   single: velocity (keyword in run.in)

``velocity``
================

This keyword initializes atomic velocities at a specified temperature when ``model.xyz`` contains no velocity data.

Syntax
------

::

    velocity <initial_temperature> [seed <seed_number>]

Parameters
----------

* ``initial_temperature`` is a positive temperature in kelvin (K).
* The optional positive integer ``seed_number`` makes the randomly generated velocities reproducible.

Output
------

None.

Examples
--------

Initialize velocities at 10 K::

    velocity 10

Notes
-----

* Use ``velocity`` at most once, following the :ref:`command order in run.in <run_in_command_order>`.
  :ref:`Subsequent runs <multiple_runs>` continue with the current velocities.
* Velocities supplied as ``vel:R:3`` in :ref:`model.xyz <model_xyz>` take precedence.
  Otherwise the initial temperature defaults to 300 K. Set the thermostat target separately with :ref:`ensemble <kw_ensemble>`.
* The generated velocities have zero total linear and angular momenta.
  Equilibrate before collecting data as the initial distribution is non-Maxwellian.
