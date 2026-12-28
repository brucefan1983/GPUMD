.. _kw_compute_shc:
.. index::
   single: compute_shc (keyword in run.in)
   single: Spectral heat current

``compute_shc``
===================

Compute the virial-velocity correlation and spectral heat current (:term:`SHC`) during a nonequilibrium run [Fan2019]_.

Syntax
------

.. code::

   compute_shc <sample_interval> <Nc> <transport_direction> <num_omega> <max_omega> [{<optional_arg>}]

Parameters
----------

* ``sample_interval`` is the number of MD steps between samples (1 to 50).
  Use a fixed :ref:`time step <kw_time_step>`.
* ``Nc`` is the number of correlation points at nonnegative times (100 to 1000).
  The run must contain at least ``Nc`` samples.
* ``transport_direction`` selects the measured component (0, 1 or 2 for :math:`x,y,z`).
* ``num_omega`` sets the number of frequency points. Set it to zero for the time correlation alone.
* ``max_omega`` is the positive maximum angular frequency in rad/ps.
  For a spectrum, the grid runs from ``max_omega / num_omega`` to ``max_omega`` in equal steps.

By default, the sum includes all atoms. Use ``group <grouping_method> <group_id>`` to select a group in :ref:`model.xyz <model_xyz>`.
Set ``group_id`` to ``-1`` to calculate separate results for every group except group 0.

Output
------

The results are written to :ref:`shc.out <shc_out>`.

Examples
--------

For :ref:`HNEMD <kw_compute_hnemd>`, sample the whole system along :math:`x` every two steps::

  compute_shc 2 250 0 1000 400.0

For :ref:`NEMD <kw_ensemble_heat>` with two heat-flow paths in a periodic cell, sample each path separately to avoid cancellation.
For example, if groups 1 and 2 of grouping method 1 cover the two paths along :math:`y` and group 0 contains the baths, use::

  compute_shc 1 500 1 500 200.0 group 1 -1

Notes
-----

For the selected direction :math:`\alpha`, the correlation is [Gabourie2021]_

.. math::

   K_\alpha(t) = \sum_i \left\langle
   [\mathbf W_i(0)\cdot\boldsymbol v_i(t)]_\alpha \right\rangle.

The sum runs over the selected atoms, with per-atom virials :math:`\mathbf W_i` and velocities :math:`\boldsymbol v_i`.
For in-plane and out-of-plane analysis, orient the basal plane in the :math:`xy` plane.
For large systems, select only the groups of interest to reduce memory use.
