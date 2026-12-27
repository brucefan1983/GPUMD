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

The weight must be finite and non-negative (default 0).
A positive value requires ``model nep_spin`` and :ref:`response.xyz <response_xyz>` in the working directory.
At zero weight, ``nep`` ignores the file.

Every candidate is evaluated on all response groups in each SNES generation after initialization.
Ordinary :ref:`batches <kw_batch>` do not split the groups.
Response frames contribute only to this loss and reuse the energy reference and scaler from ordinary training data.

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
At zero moment it uses Cartesian differences.
Each group has equal weight.
Two Huber terms compare the centered curves and the group means, with relative weights 1 and 0.25.
Both use the uncentered target RMS response for normalization, with a minimum scale of :math:`10^{-6}`.
The path coordinate determines the derivative and carries no additional weight.
