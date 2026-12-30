.. _kw_compute_dos:
.. index::
   single: compute_dos (keyword in run.in)

``compute_dos``
===================

Calculate the phonon density of states (:term:`PDOS`) from the mass-weighted velocity autocorrelation (:term:`VAC`).

Syntax
------

::

  compute_dos <sample_interval> <Nc> <omega_max> [group <grouping_method> <group_id>] [num_dos_points <points>]

Parameters
----------

* ``sample_interval`` is the positive number of MD steps between velocity samples.
* ``Nc`` sets the number of correlation points, from 1 to the number of samples.
* ``omega_max`` is the maximum angular frequency in rad/ps.
  Use a fixed :ref:`time step <kw_time_step>`. For a velocity sampling interval :math:`\delta t` in ps, require :math:`0<\omega_{\max}\le\pi/\delta t`.
* ``group`` selects one :ref:`group <grouping_methods>` (default all atoms).
  Set the group ID to ``-1`` for separate results for every group, including group 0.
* ``num_dos_points`` sets the positive number of frequency points (default ``Nc``).

The two options may appear in either order.

Output
------

See :ref:`mvac.out <mvac_out>` for the normalized VAC and :ref:`dos.out <dos_out>` for the spectrum and its normalization.

Examples
--------

Sample group 2 of grouping method 1 every five steps.
Use 200 correlation points and 300 frequency points up to 400 rad/ps::

  compute_dos 5 200 400.0 group 1 2 num_dos_points 300

Notes
-----

None.
