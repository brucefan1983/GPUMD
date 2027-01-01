.. _kw_population:
.. index::
   single: population (keyword in nep.in)

``population``
==================

This keyword sets the size of the population used by the :term:`SNES` algorithm [Schaul2011]_.

Syntax
------

::

  population <population_size>

Parameters
----------

Give an integer from 10 to 200 (default 50).

Output
------

None.

Examples
--------

::

  population 50

Notes
-----

The population size, including the default, is rounded up to a multiple of the number of GPUs used for training.
