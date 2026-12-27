.. _kw_compute_hac:
.. _green_kubo_method:
.. _heat_current_autocorrelation:
.. _running_thermal_conductivity:
.. index::
   single: compute_hac (keyword in run.in)
   single: Green-Kubo method

``compute_hac``
===================

Compute the heat current autocorrelation (:term:`HAC`) and running thermal conductivity (:term:`RTC`) using the Green-Kubo method.

Syntax
------

::

  compute_hac <sampling_interval> <correlation_steps> <output_interval>

Parameters
----------

All three arguments are positive integers.

* ``sampling_interval`` is the number of MD steps between heat current samples.
* ``correlation_steps`` is the number of correlation points, at most the number of samples in the run.
* ``output_interval`` is the number of consecutive correlation points averaged per output row.
  Only complete blocks are written.

Use a fixed time step and establish a positive reference temperature with a thermostatted ensemble.
For NVE production, first run a thermostatted ensemble in the same GPUMD execution.
The final target temperature is retained for subsequent NVE runs.

Output
------

The results will be written to the :ref:`hac.out output file <hac_out>`.

Examples
--------

After equilibration at the reference temperature, sample every 10 fs during a 10 ns NVE run::

   ensemble nve
   time_step 1
   compute_hac 10 100000 1
   run 10000000

This gives 100000 rows covering approximately 1 ns of correlation time.
Use ``compute_hac 10 100000 10`` to average every 10 points and write 10000 rows.

Notes
-----

For direction :math:`\alpha`, the RTC is

.. math::

   \kappa_{\alpha\alpha}(t) = \frac{1}{k_{\rm B}T^2V}
   \int_0^t \langle J_\alpha(0) J_\alpha(t')\rangle\,dt'.

Here :math:`T` is the reference temperature, :math:`V` the cell volume and the brackets denote an average over time origins.
The current includes only the potential contribution.
When convection matters, record both ``jp`` and ``jk`` with :ref:`compute <kw_compute>` and correlate their sum in post-processing.
