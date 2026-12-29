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
For a positive weight, supply complete rotation paths in ``response.xyz`` during training.

.. index::
   single: response.xyz (input file)

.. _response_xyz:

``response.xyz``
^^^^^^^^^^^^^^^^

Use the :ref:`NEP-spin XYZ format <train_test_xyz>` with ``mforce:R:3`` in every frame.
Give the final converged constrained-DFT moments in ``spin:R:3``.
Add ``response_probe=rotation``, a path identifier ``response_group`` and a finite ``response_coordinate`` to each frame header.
Use radians for angles.

Within each group, keep the atom order, species, positions and cell fixed.
Provide at least three frames with distinct coordinates and vary at least one :ref:`active moment <kw_spin_type>`.
Keep angular separations within each three-point stencil below :math:`\pi`.

Assign each complete rotation path to either training or testing, with distinct group names for the two sets.
To include a response frame in the ordinary training loss, also put it in ``train.xyz``.

Output
------

None.

Examples
--------

In ``nep.in``::

  lambda_spin_response 1.0

For three frames on the same path, add the following fields to their respective headers in ``response.xyz``::

  response_probe=rotation response_group=scan-a response_coordinate=0.0
  response_probe=rotation response_group=scan-a response_coordinate=0.1
  response_probe=rotation response_group=scan-a response_coordinate=0.2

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

``nep`` sorts each path by coordinate and estimates the derivatives of the active moments from adjacent frames, including changes in magnitude.
The loss compares the mean response and the centered curve for each group. All groups have equal weight.
