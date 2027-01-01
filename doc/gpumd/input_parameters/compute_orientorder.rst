.. _kw_compute_orientorder:
.. index::
   single: compute_orientorder (keyword in run.in)

``compute_orientorder``
============================

This keyword computes the local, rotationally invariant Steinhardt order parameters
:math:`q_l` and :math:`w_l`, as described in [Steinhardt1983]_ and [Mickel2013]_.

Syntax
------

::

  compute_orientorder <interval> <mode_type> <mode_parameter> <ndegrees> <degree1> ... <degreeN> [<average> [<wl> [<wlhat>]]]

Parameters
----------

* ``interval`` is the positive sampling interval in MD steps.
* ``mode_type`` selects the neighbors:

  * ``cutoff``: ``mode_parameter`` is a positive cutoff distance in Å.
  * ``nnn``: ``mode_parameter`` is a positive number of nearest neighbors.
    If fewer than this number are found within 6 Å, the result for that atom is zero.

* ``ndegrees`` is the positive number of spherical-harmonic degrees to calculate.
* ``degree1`` through ``degreeN`` are non-negative integer degrees.
  Use degrees below 56 when enabling ``wl`` or ``wlhat``.
* ``average`` enables the averaged definition.
* ``wl`` enables the unnormalized invariant :math:`w_l`.
* ``wlhat`` enables the normalized :math:`w_l`.

The three optional flags use 0 (disabled, the default) or 1 (enabled).
They are positional: supply earlier flags when setting a later one.

.. _orientorder_out:

Output
------

.. index::
   single: orientorder.out (output file)

Each sample appends a block to ``orientorder.out`` beginning with ``step = <step>`` and a line of column names.
Each subsequent row gives one atom's :math:`q_l` values followed by the requested :math:`w_l` and :math:`\hat{w}_l` values, each in input degree order.
For degrees 4 and 6 with both options, the columns are ``ql4 ql6 wl4 wl6 wlhat4 wlhat6``.

Examples
--------

Compute degrees 4, 6, and 8 every 100 steps using a 4 Å cutoff::

  compute_orientorder 100 cutoff 4.0 3 4 6 8

Use the averaged definition and output both forms of :math:`w_l`::

  compute_orientorder 100 nnn 12 2 4 6 1 1 1

Notes
-----

In each periodic direction the box thickness must exceed twice the cutoff (12 Å for ``nnn``).
For a center :math:`i` with :math:`N_b` neighbors, the bond coefficients and second-order invariant are

.. math::

    q_{lm}(i) = \frac{1}{N_b}\sum_{j=1}^{N_b}Y_{lm}(\hat{\mathbf r}_{ij}),
    \qquad
    q_l(i) = \sqrt{\frac{4\pi}{2l+1}\sum_m |q_{lm}(i)|^2}.

With the first optional flag set to 1, the coefficients are averaged over the center and its neighbors before computing the invariants.
The normalized third-order invariant is :math:`\hat{w}_l = w_l / (\sum_m |q_{lm}|^2)^{3/2}`.
See [Steinhardt1983]_ for the definition of :math:`w_l`.
