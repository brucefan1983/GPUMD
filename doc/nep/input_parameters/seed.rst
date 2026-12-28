.. _kw_seed:
.. index::
   single: seed (keyword in nep.in)

``seed``
============

Set the random seed for SNES initialization and population sampling.
The same seed reproduces the random draws. Trained models can still differ.

Syntax
------

::

  seed <seed>

Parameters
----------

Here, ``<seed>`` is a non-negative integer.
Without this keyword initialization uses the clock, and the population draws use a fixed seed.

Output
------

None.

Examples
--------

::

  seed 12345

Notes
-----

None.
