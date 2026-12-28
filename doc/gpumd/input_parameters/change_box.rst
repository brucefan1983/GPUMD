.. _kw_change_box:
.. index::
   single: change_box (keyword in run.in)

``change_box``
==================

Change the simulation cell and atomic positions immediately.
For gradual deformation during a run, use :ref:`deform <kw_deform>`.

Syntax
------

::

  change_box <delta>
  change_box <delta_xx> <delta_yy> <delta_zz>
  change_box <delta_xx> <delta_yy> <delta_zz> <epsilon_yz> <epsilon_xz> <epsilon_xy>

Parameters
----------

The diagonal increments :math:`\delta_{xx}`, :math:`\delta_{yy}`, and :math:`\delta_{zz}` are lengths in Å.
A single value :math:`\delta` sets all three increments to the same value.
The six-parameter form also applies dimensionless shear strains in the order :math:`yz`, :math:`xz`, :math:`xy` to an orthogonal or triclinic box.
Omitted shear strains are zero.

The deformation matrix is

.. math::

   \mu =
   \begin{pmatrix}
   1 + \delta_{xx}/a_x & \epsilon_{xy} & \epsilon_{xz} \\
   \epsilon_{xy} & 1 + \delta_{yy}/b_y & \epsilon_{yz} \\
   \epsilon_{xz} & \epsilon_{yz} & 1 + \delta_{zz}/c_z
   \end{pmatrix}.

Here :math:`a_x`, :math:`b_y`, and :math:`c_z` are the original diagonal box components.
For a zero component, use a zero increment. The corresponding diagonal element of :math:`\mu` is then 1.
Each shear strain sets both symmetric off-diagonal elements.
In the small-strain limit, the engineering shear strain is :math:`\gamma_{\alpha\beta}=2\epsilon_{\alpha\beta}` for :math:`\alpha\ne\beta`.

Output
------

None.

Examples
--------

Increase an orthogonal box length from 100 to 101 Å along x and scale the x coordinates by 1.01::

  change_box 1 0 0

Notes
-----

Use ``change_box`` before the first :ref:`path-integral run <kw_ensemble_pimd>`, which initializes the bead coordinates.

GPUMD applies :math:`\mu` to each cell vector and atomic position.
Fractional coordinates and velocities are unchanged.
