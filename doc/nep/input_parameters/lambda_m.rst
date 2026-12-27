.. _kw_lambda_m:
.. index::
   single: lambda_m (keyword in nep.in)

``lambda_m``
=================

This keyword sets the weight of Cartesian magnetic-force RMSE in the loss.

Syntax
------

::

  lambda_m <weight>

Alternatively, use both of the following keywords::

  lambda_m_parallel <weight_parallel>
  lambda_m_perp <weight_perp>

Parameters
----------

The Cartesian magnetic force :math:`\boldsymbol{M}_i=-\partial U/\partial\boldsymbol{s}_i` is in eV/muB.
Use ``lambda_m`` (default 1) to weight its RMSE.
Only atoms enabled by :ref:`spin_type <kw_spin_type>` in frames containing ``mforce:R:3`` contribute.
Each contributes three components, even at zero spin.

For separate magnitude and direction losses, replace ``lambda_m`` with both ``lambda_m_parallel`` and ``lambda_m_perp``.
Use finite non-negative weights. Zero disables the corresponding term.

Output
------

Separate weights add parallel and perpendicular training and test RMSEs to :ref:`loss.out <loss_out>`.
The Cartesian and torque diagnostics remain available.

Examples
--------

Fit the Cartesian magnetic force::

  lambda_m 1.0

Alternatively, fit parallel and perpendicular components with separate weights::

  lambda_m_parallel 1.0
  lambda_m_perp 1.0

Notes
-----

.. _kw_lambda_m_parallel:
.. _kw_lambda_m_perp:
.. index::
   single: lambda_m_parallel (keyword in nep.in)
   single: lambda_m_perp (keyword in nep.in)

Independent parallel and perpendicular losses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For residual :math:`\delta\boldsymbol M_i=\boldsymbol M_i-\boldsymbol M_i^{ref}`
and the input spin direction :math:`\hat{\boldsymbol s}_i`, define

.. math::

   R_\parallel &= \sqrt{\frac{1}{N_{mag}}\sum_i
     (\delta\boldsymbol M_i\cdot\hat{\boldsymbol s}_i)^2},\\
   R_\perp &= \sqrt{\frac{1}{2N_{mag}}\sum_i
     |\delta\boldsymbol M_i-(\delta\boldsymbol M_i\cdot\hat{\boldsymbol s}_i)
       \hat{\boldsymbol s}_i|^2},\\
   L_{mag} &= \lambda_{m,\parallel}R_\parallel+
     \lambda_{m,\perp}R_\perp.

Both terms use the same :math:`N_\mathrm{mag}` labeled active atoms.
At zero spin, one third of the squared residual goes to the parallel channel and two thirds to the perpendicular channel.
Every nonzero spin defines a direction.
Training multiplies each residual by the structure weight before squaring.
The reported RMSEs are unweighted and obey :math:`3R_M^2=R_\parallel^2+2R_\perp^2`.

A fixed weighted sum of the two RMSEs cannot reproduce the Cartesian RMSE in general.
:ref:`lambda_tau <kw_lambda_tau>` separately weights torque, which depends on spin magnitude.
On restart, specify the desired weights in ``nep.in``.
