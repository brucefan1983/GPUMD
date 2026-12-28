.. _kw_fine_tune:
.. index::
   single: fine_tune (keyword in nep.in)

``fine_tune``
=================

Start training from a foundation model.

Syntax
------

::

  fine_tune <model_file> <restart_file> [<fine_tune_descriptor>]

Parameters
----------

Supply the matching model and restart files for a foundation model with the 89 elements in NEP89 order.
List the elements to extract in :ref:`type <kw_type>` and keep the foundation model's architecture in ``nep.in``.

The optional third parameter controls descriptor coefficients.
Use ``1`` (default) to update them or ``0`` to freeze them.

Output
------

None.

Examples
--------

To fine-tune Si and C from ``potentials/nep/nep89_20250409``, copy the two files to the training directory and use::

  type       2 Si C
  fine_tune  nep89_20250409.txt nep89_20250409.restart
  version    4
  zbl        2
  cutoff     6 5
  n_max      4 4
  basis_size 8 8
  l_max      4 1 1
  neuron     80

Notes
-----

``fine_tune`` takes precedence over :ref:`nep.restart <nep_restart>`. Remove the keyword to resume the fine-tuned run.
