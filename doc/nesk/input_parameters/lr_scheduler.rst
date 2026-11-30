.. _kw_nesk_lr_scheduler:
.. index::
   single: lr_scheduler (keyword in nesk.in)

``lr_scheduler``
================

This keyword configures the plateau learning-rate scheduler.

Syntax
------

::

  lr_scheduler plateau
  lr_scheduler plateau <factor> <patience> <relative_threshold> <min_lr>

Parameters
----------

``<factor>`` is a finite number strictly between 0 and 1.
``<patience>`` is a non-negative integer.
``<relative_threshold>`` is finite and non-negative.
``<min_lr>`` is finite and positive and must not exceed :ref:`learning_rate <kw_nesk_learning_rate>`.

The scheduler monitors the internal training objective averaged over the batches in each epoch.
An epoch improves the recorded best value :math:`L_\mathrm{best}` when

.. math::

   L_\mathrm{epoch}<L_\mathrm{best}(1-\mathrm{relative\_threshold}).

After more than ``<patience>`` consecutive epochs without such an improvement, the learning rate is multiplied by ``<factor>``, bounded below by ``<min_lr>``.
The consecutive-epoch counter then resets.
Training stops at the end of an epoch when the scheduler reaches ``<min_lr>``.
The test-set error does not control this scheduler.

Default
-------

When the keyword is omitted, the factor is 0.5, the relative threshold is ``3e-4``, and the minimum learning rate is ``1e-6``.
Patience is selected automatically: 15 for one estimated AdamW update per epoch, and 5 otherwise.

The explicit short form ``lr_scheduler plateau`` uses patience 5 with these same other defaults.

Examples
--------

::

  lr_scheduler plateau 0.5 20 3e-4 1e-6

Notes
-----

When :ref:`band_curriculum <kw_nesk_band_curriculum>` is enabled, monitoring begins after the curriculum period.
Specify all four numeric values when using the long form.
