.. _kw_nesk_seed:
.. index::
   single: seed (keyword in nesk.in)

``seed``
========

This keyword sets the random seed for parameter initialization and training batches.

Syntax
------

::

  seed <seed>

Parameters
----------

``<seed>`` must be a non-negative integer.

Default
-------

``seed 2024``

Notes
-----

For reproducible comparisons, keep the seed, input data, training settings, executable, and execution environment fixed.
