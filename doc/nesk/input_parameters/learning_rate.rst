.. _kw_nesk_learning_rate:
.. index::
   single: learning_rate (keyword in nesk.in)

``learning_rate``
=================

This keyword sets the initial learning rate of the AdamW optimizer.

Syntax
------

::

  learning_rate <learning_rate>

Parameters
----------

``<learning_rate>`` must be finite and at least ``1e-5``.

Default
-------

``learning_rate 0.01``

Examples
--------

::

  learning_rate 0.001

Notes
-----

The learning rate is reduced automatically when the training objective stops improving.
