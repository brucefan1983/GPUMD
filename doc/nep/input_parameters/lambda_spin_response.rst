.. _kw_lambda_spin_response:
.. index::
   single: lambda_spin_response (keyword in nep.in)

``lambda_spin_response``
=============================

This keyword sets the weight of grouped magnetic-response loss.

Syntax
------

::

  lambda_spin_response <weight>

Parameters
----------

Use a non-negative weight (default 0) with ``model nep_spin``.
For a positive weight, supply :ref:`response.xyz <response_xyz>` during training.

Output
------

None.

Examples
--------

::

  lambda_spin_response 1.0

Notes
-----

.. _nep_spin_response:

Response along a rotation path
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a path parameterized by :math:`\theta`, the loss compares predicted and reference responses

.. math::

   G = -\frac{\partial U}{\partial\theta}
     = \sum_i \boldsymbol{M}_i \cdot
       \frac{\partial \boldsymbol{s}_i}{\partial\theta}.

``nep`` estimates the derivatives of the active moments from adjacent frames, including changes in magnitude.
The loss compares the mean response and the centered curve for each group. All groups have equal weight.
