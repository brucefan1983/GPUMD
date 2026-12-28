.. _kw_spin_wall:
.. index::
   single: spin_wall (keyword in nep.in)

``spin_wall``
=================

For ``model nep_spin``, penalize magnetic moment magnitudes outside a selected range.
Both walls are off by default for new training.

Syntax
------

::

  spin_wall <lower> <upper>
  spin_wall <lower_1> <upper_1> ... <lower_N> <upper_N>

Parameters
----------

Give one pair of walls for all active elements or one pair per element in :ref:`type <kw_type>` order on a single line.
Use ``0 0 0 0`` for elements excluded by :ref:`spin_type <kw_spin_type>`.
Specify each wall in one of two ways.

* ``<threshold> <stiffness>`` sets a numeric threshold.
* ``auto <margin> <stiffness>`` (training only) uses the smallest training magnitude minus the margin for a lower wall, or the largest plus the margin for an upper wall.
  Thresholds are determined separately for each element in ``train.xyz``.
  Missing training atoms or a nonpositive result disable that wall.

Thresholds and non-negative margins are in :math:`\mu_\mathrm{B}`.
Enabled thresholds must be positive, with the lower below the upper.
Lower and upper stiffnesses are in :math:`\mathrm{eV}/\mu_\mathrm{B}` and :math:`\mathrm{eV}/\mu_\mathrm{B}^3`, respectively.
Zero stiffness disables a wall.

Output
------

With walls enabled, :ref:`nep.txt <nep_txt>` stores four numbers per element, lower pair first, with ``0 0`` for a disabled side.

Examples
--------

Use only an upper wall at :math:`5.5\,\mu_\mathrm{B}`::

  spin_wall 0 0 5.5 2.0

Apply two walls to Fe, only an automatic upper wall to Co and none to O::

  type 3 Fe Co O
  spin_type Fe Co
  spin_wall auto 0.2 1.5  3.5 2.0   0 0  auto 0.5 1.0   0 0 0 0

Notes
-----

The walls exert longitudinal magnetic forces and allow excursions beyond the thresholds.
For moment magnitude :math:`s`, the energy penalties outside the allowed range are

.. math::

   E_\mathrm{low} &= \frac{k_\mathrm{lo}s_\mathrm{lo}}{3}
   \left(1 - \frac{s^2}{s_\mathrm{lo}^2}\right)^3 \quad (s < s_\mathrm{lo}),\\
   E_\mathrm{high} &= \frac{k_\mathrm{hi}}{3}(s-s_\mathrm{hi})^3 \quad (s > s_\mathrm{hi}).

At zero moment the lower-wall force vanishes.
Neither wall contributes directly to atomic forces, virials or torque.

Omit ``spin_wall`` to use the saved walls for prediction or restart.
For prediction, use only numeric values to override both sides. Use ``spin_wall 0 0 0 0`` to disable all walls.
On restart, ``auto`` with positive stiffness reuses saved values. Numeric and disabled walls must match the model.
