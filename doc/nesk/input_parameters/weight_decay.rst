.. _kw_nesk_weight_decay:
.. index::
   single: weight_decay (keyword in nesk.in)

``weight_decay``
================

This keyword sets the decoupled weight decay used by AdamW.

Syntax
------

::

  weight_decay <weight_decay>

Parameters
----------

A positive value shrinks the onsite, hopping and descriptor parameters toward zero.
Set ``weight_decay 0`` to disable decay.

Default
-------

``weight_decay 0.005``

Examples
--------

::

  weight_decay 0.0001

Notes
-----

The RMSE in :ref:`loss.out <nesk_loss_out>` measures band errors alone.
