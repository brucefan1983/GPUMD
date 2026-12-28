.. _response_xyz:

``response.xyz``
================

For training with a positive :ref:`lambda_spin_response <kw_lambda_spin_response>`, place ``response.xyz`` beside ``nep.in``.
Include complete rotation paths.

Frame format
------------

Use the :ref:`NEP-spin XYZ format <train_test_xyz>` and :ref:`spin_type <kw_spin_type>` selection.
Supply ``Lattice``, ``energy``, ``species:S:1``, ``pos:R:3``, ``force:R:3``, ``spin:R:3`` and ``mforce:R:3`` in every frame.
Use the final converged constrained-DFT moments. The virial is optional.

Add these fields to the header of each frame::

   response_probe=rotation response_group=scan-a response_coordinate=0.0

Identify each path with ``response_group``.
Within a group, keep atom order, species, positions and cell fixed.
Supply at least three frames per group, each with a unique, finite ``response_coordinate``. Use radians for angles.
At least one active magnetic moment must vary along the path.
``nep`` sorts each path by coordinate and determines the :ref:`response <nep_spin_response>` from the final moments.
Omit ``spin_tangent``.
Keep angular separations within each three-point stencil below :math:`\pi` by inserting intermediate frames if needed.

Data separation
---------------

Response frames contribute only to the response loss.
Include a frame in ``train.xyz`` as well to use it for ordinary training.

Keep each physical scan entirely on one side of the training/test split.
With the response loss enabled, test group names must be distinct from those in both ``train.xyz`` and ``response.xyz``.
A test frame matching a response frame in cell, ordered species, positions and spins is rejected even with a different group name.
Check separately for atom permutations and equivalent periodic images.
