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

AdamW uses first- and second-moment coefficients of 0.9 and 0.999, respectively, and a denominator offset of ``1e-8``.
The learning rate is reduced automatically when the training objective stops improving.
