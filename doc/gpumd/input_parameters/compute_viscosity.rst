.. _kw_compute_viscosity:
.. index::
   single: compute_viscosity (keyword in run.in)

``compute_viscosity``
=========================

This keyword can be used to calculate the stress autocorrelation function and viscosity using the Green-Kubo method.

Syntax
------

::

  compute_viscosity <sampling_interval> <correlation_steps>

Parameters
----------

The first parameter is the sampling interval for the stress data.
The second parameter is the total number of correlation steps.

Use a fixed time step and establish a positive reference temperature with a thermostatted ensemble.
For NVE production, first run a thermostatted ensemble in the same GPUMD execution.
The final target temperature is retained for subsequent NVE runs.

NEP-spin potentials are currently unsupported.

Output
------

The results will be written to the :ref:`viscosity.out output file <viscosity_out>`.

Examples
--------

None.

Notes
-----

None.
