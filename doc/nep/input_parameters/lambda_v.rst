.. _kw_lambda_v:
.. index::
   single: lambda_v (keyword in nep.in)

``lambda_v``
================

This keyword weights the virial error for energy models or the dipole or polarizability error for TNEP.

Syntax
------

::

  lambda_v <weight>

Parameters
----------

Use a non-negative weight.
For energy models, it defaults to 0.2 in the :ref:`training loss <nep_loss_function>`.
Only structures with virial or stress labels contribute to the virial RMSE (eV/atom).
For ordinary energy models, each labeled structure contributes six components.
For ``model nep_spin``, supply a full :ref:`virial tensor <train_test_xyz>`.
All nine components count, even for symmetric or zero tensors.
The RMSE is the square root of the mean squared residual over all contributing components.

For ``model nep_dipole`` and ``model nep_polarizability``, the default is 1 and both ``lambda_e`` and ``lambda_f`` are set to zero.
Use :ref:`atomic_v <kw_atomic_v>` to select global or atomic targets.

Output
------

None.

Examples
--------

::

  lambda_v 0.2

Notes
-----

In the virial loss, the structure ``weight`` multiplies each residual before squaring.
:ref:`lambda_shear <kw_lambda_shear>` also multiplies each off-diagonal residual.
The reported RMSE uses unweighted residuals.
