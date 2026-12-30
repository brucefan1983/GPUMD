.. _kw_compute_msd:
.. index::
   single: compute_msd (keyword in run.in)

``compute_msd``
===================

Compute the mean-square displacement (:term:`MSD`) from unwrapped positions and the corresponding self-diffusion coefficient (:term:`SDC`).

Syntax
------

::

  compute_msd <sample_interval> <Nc> [<option> ...]

Parameters
----------

* ``sample_interval`` gives the positive number of MD steps between position samples.
* ``Nc`` sets the number of correlation points, from 1 to the number of samples in the run.
  Include zero lag and use a fixed :ref:`time step <kw_time_step>`.

By default, the calculation covers all atoms.
Use each option at most once, in any order.

* ``group <grouping_method> <group_id>`` selects one :ref:`group <grouping_methods>`.
* ``all_groups <grouping_method>`` selects every group separately.
  Choose either this option or ``group``.
* ``save_every <interval>`` saves intermediate averages without resetting them.
  Choose a positive multiple of ``sample_interval`` in MD steps.
  Copies are written only at common multiples of both intervals once ``Nc`` samples are available.

.. _msd_out:

Output
------

.. index::
   single: msd.out (output file)

Each run appends the final results to ``msd.out`` and any intermediate copies to ``msd_step<step>.out``, using the step number within this run.
Each block contains a ``#`` header and ``Nc`` data rows.
The header records the command, format version, atom and group counts, group sizes, initial cell vectors, sampling interval and column labels.

* Column 1 — correlation time in ps, starting at zero and increasing by the sampling interval.
* Columns 2–4 — MSD along :math:`x,y,z` in Å².
* Columns 5–7 — SDC along :math:`x,y,z` in Å²/ps.

With ``all_groups``, the six result columns repeat for each group in ascending order from group 0.
For :math:`M` groups there are :math:`1+6M` columns, including the shared time column.

Examples
--------

Sample every five steps for each group of grouping method 1.
The first copy is ``msd_step100000.out``::

  compute_msd 5 200 all_groups 1 save_every 100000

Notes
-----

Each directional SDC is half the backward difference of the corresponding MSD divided by the sampling time.
The value at zero lag is set to zero.
