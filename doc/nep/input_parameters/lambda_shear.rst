.. _kw_lambda_shear:
.. index::
   single: lambda_shear (keyword in nep.in)

``lambda_shear``
====================

This keyword adjusts the weight of shear virials in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_shear <weight>

Parameters
----------

The weight must be non-negative and defaults to 1.
It multiplies off-diagonal residuals before squaring them in the virial RMSE.
:ref:`lambda_v <kw_lambda_v>` weights the resulting RMSE.

Output
------

None.

Examples
--------

::

  lambda_shear 0.1

Notes
-----

For polarizability models with ``atomic_v 0``, the same weight applies to the off-diagonal components of the total polarizability.
