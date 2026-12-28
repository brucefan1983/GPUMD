.. _kw_force_delta:
.. index::
   single: force_delta (keyword in nep.in)

``force_delta``
===================

Give smaller reference forces more relative weight in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  force_delta <delta>

Parameters
----------

Give a non-negative force scale in eV/Å. The default 0 disables this weighting.

Output
------

None.

Examples
--------

::

  force_delta 1.0

Notes
-----

For :math:`\delta>0`, the squared force error of atom :math:`i` is multiplied by

.. math::

   \frac{\delta}{\delta+\|\boldsymbol{F}_i^\mathrm{tar}\|}.

Smaller :math:`\delta` suppresses the contribution of large forces more strongly.
The reported force RMSE is unchanged by this weighting.
