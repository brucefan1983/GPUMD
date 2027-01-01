.. _kw_lambda_f:
.. index::
   single: lambda_f (keyword in nep.in)

``lambda_f``
================

Set the weight of the force-component RMSE in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_f <weight>

Parameters
----------

For energy models, give a non-negative weight (default 2).

Output
------

None.

Examples
--------

::

  lambda_f 2.0

Notes
-----

None.
