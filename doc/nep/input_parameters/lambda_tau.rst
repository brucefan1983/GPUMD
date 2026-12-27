.. _kw_lambda_tau:
.. index::
   single: lambda_tau (keyword in nep.in)

``lambda_tau``
===================

This keyword sets the weight of spin-torque RMSE in the loss.

Syntax
------

::

  lambda_tau <weight>

Parameters
----------

Give a non-negative weight (default 0) for the torque
:math:`\boldsymbol{\tau}_i=\boldsymbol{s}_i\times\boldsymbol{M}_i`.
Torque depends on the transverse magnetic force and scales with spin magnitude.
To fit rotations alone, set :ref:`lambda_m <kw_lambda_m>` to 0 and use a positive ``lambda_tau``.

The RMSE counts two degrees of freedom per atom with ``mforce:R:3`` labels, an active :ref:`spin type <kw_spin_type>` and :math:`|\boldsymbol{s}_i|^2 > 10^{-20}\,\mu_\mathrm{B}^2`.

Output
------

None.

Examples
--------

::

  lambda_tau 1.0

Notes
-----

None.
