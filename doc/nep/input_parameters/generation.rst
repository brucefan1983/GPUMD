.. _kw_generation:
.. index::
   single: generation (keyword in nep.in)

``generation``
==================

Set the number of :term:`SNES` generations [Schaul2011]_.

Syntax
------

::

  generation <number_of_generations>

Parameters
----------

Give an integer from 0 to 10,000,000 (default 100,000).

Output
------

None.

Examples
--------

::

  generation 100000

Notes
-----

Check convergence in :ref:`loss.out <loss_out>`. Complex systems may require up to a million generations.
