.. _kw_lambda_1:
.. index::
   single: lambda_1 (keyword in nep.in)

``lambda_1``
================

Weight the :math:`\mathcal{L}_1` regularization term in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_1 <weight>

Parameters
----------

Give a non-negative weight.
The default is :math:`\sqrt{N_\mathrm{par}/N_\mathrm{typ}}/1000` for :math:`N_\mathrm{par}` fitted parameters and :math:`N_\mathrm{typ}` atom types.

Output
------

None.

Examples
--------

::

  lambda_1 0.05

Notes
-----

None.
