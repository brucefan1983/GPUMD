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

To fine-tune NEP89 for PbTe, copy the model and restart files from ``potentials/nep/nep89_20250409`` to the training directory.
The `complete input file <https://github.com/brucefan1983/GPUMD/blob/master/potentials/nep/nep89_20250409/nep.in>`_ starts with::

  type       2 Te Pb
  fine_tune  nep89_20250409.txt nep89_20250409.restart

Notes
-----

``fine_tune`` takes precedence over :ref:`nep.restart <nep_restart>`. Remove the keyword to resume the fine-tuned run.
