.. _kw_lambda_e:
.. index::
   single: lambda_e (keyword in nep.in)

``lambda_e``
================

Set the weight of the energy RMSE per atom in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_e <weight>

Parameters
----------

For energy models, give a non-negative weight (default 1).

Output
------

None.

Examples
--------

::

  lambda_e 1.0

Notes
-----

To emphasize energy accuracy late in training, try a small weight (e.g., 0.1) initially and a larger one (e.g., 10) on :ref:`restart <nep_restart>`. Monitor the force and virial errors as well.
