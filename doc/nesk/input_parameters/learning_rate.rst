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

``<learning_rate>`` must be finite and positive.
It must be at least the minimum learning rate specified by :ref:`lr_scheduler <kw_nesk_lr_scheduler>`.

Default
-------

``learning_rate 0.001``

Examples
--------

::

  learning_rate 0.001

Notes
-----

AdamW uses first- and second-moment coefficients of 0.9 and 0.999, respectively, and a denominator offset of ``1e-8``.
The plateau scheduler adjusts the learning rate during training.
