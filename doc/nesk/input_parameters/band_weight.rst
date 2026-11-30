.. _kw_nesk_band_weight:
.. index::
   single: band_weight (keyword in nesk.in)

``band_weight``
===============

This keyword assigns relative weights to selected reference bands during training or prediction error evaluation.

Syntax
------

::

  band_weight <min> <max> <weight>

Parameters
----------

The zero-based, half-open interval ``[<min>, <max>)`` must lie inside :ref:`band_range <kw_nesk_band_range>`.
``<weight>`` must be finite and non-negative.
At least one selected band must have positive weight.
When :ref:`band_curriculum <kw_nesk_band_curriculum>` is enabled, the lowest selected band must have positive weight.

The keyword can occur multiple times.
A later interval replaces earlier weights where the intervals overlap.
Weights are normalized by their total when evaluating the band error.

Default
-------

All selected bands have weight 1.

Examples
--------

::

  band_range 0 6
  band_weight 0 4 1
  band_weight 4 6 0.2

Notes
-----

A zero weight excludes a band from the error calculation but leaves its column in the band output.
The weights are calculation controls and are not stored in the model file.
