.. _kw_lambda_2:
.. index::
   single: lambda_2 (keyword in nep.in)

``lambda_2``
================

Weight the :math:`\mathcal{L}_2` regularization term in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_2 <weight>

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

  lambda_2 0.05

Notes
-----

None.
