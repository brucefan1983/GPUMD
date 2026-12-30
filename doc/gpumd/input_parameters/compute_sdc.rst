.. _kw_compute_sdc:
.. index::
   single: compute_sdc (keyword in run.in)

``compute_sdc``
===================

Compute the velocity autocorrelation (:term:`VAC`) and integrate it to obtain the self-diffusion coefficient (:term:`SDC`).

Syntax
------

::

  compute_sdc <sample_interval> <Nc> [group <group_method> <group>]

Parameters
----------

* ``sample_interval``: Positive integer giving the number of MD steps between velocity samples.
* ``Nc``: Positive integer giving the number of correlation points, including zero correlation time.
* ``group <group_method> <group>``: Optional selection of a group defined in :ref:`model.xyz <grouping_methods>`.
  Without this option, all atoms are included.

.. _sdc_out:

Output
------

.. index::
   single: sdc.out (output file)

Each run appends a ``#`` header and ``Nc`` data rows to ``sdc.out``.
The header records the command, format version, atom count, cell, sampling interval and column labels.

* Column 1 — correlation time in ps, starting at zero and increasing by the sampling interval.
* Columns 2–4 — VAC along :math:`x,y,z` in Å²/ps².
* Columns 5–7 — SDC along :math:`x,y,z` in Å²/ps.

Examples
--------

Sample velocities every 5 steps and calculate 200 correlation points for group 1 of grouping method 1::

  compute_sdc 5 200 group 1 1

Notes
-----

Use a fixed :ref:`time step <kw_time_step>` and collect at least ``Nc`` velocity samples per run.
