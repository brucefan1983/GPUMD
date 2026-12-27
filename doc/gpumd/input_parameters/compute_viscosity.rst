.. _kw_compute_viscosity:
.. index::
   single: compute_viscosity (keyword in run.in)

``compute_viscosity``
=========================

Calculate stress autocorrelations and running viscosities using the Green-Kubo method.

Syntax
------

::

  compute_viscosity <sampling_interval> <correlation_steps>

Parameters
----------

* ``sampling_interval`` gives the positive number of MD steps between stress samples.
* ``correlation_steps`` sets the number of correlation points, from 1 to the number of samples.

Use a fixed time step and a positive reference temperature.
For NVE production, first run a thermostat at the desired temperature in the same execution.
This calculation is unavailable with NEP-Spin.

Output
------

See :ref:`viscosity.out <viscosity_out>` for the tensor components and how to obtain shear and bulk viscosities.

Examples
--------

::

  compute_viscosity 5 2000

Notes
-----

None.
