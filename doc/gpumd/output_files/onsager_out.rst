.. _onsager_out:
.. index::
   single: onsager.out (output file)

``onsager.out``
===============

The :ref:`compute_hnemdec <kw_compute_hnemdec>` command appends one row of block averages per ``output_interval`` MD steps.
For :math:`M` elements there are :math:`3(M+1)` columns and no time column.

File format
-----------

A field along :math:`\mu` driving current :math:`b` gives three responses :math:`L_{x\mu}^{ab},L_{y\mu}^{ab},L_{z\mu}^{ab}` for each current :math:`a`.

* Columns 1–3 give the heat response, including potential and convective contributions.
* Columns :math:`3i+1` through :math:`3i+3` give the momentum response of element :math:`i`, counting from 1.

Apply the following factors to the printed values to convert to SI units.

.. list-table::
   :header-rows: 1

   * - Response
     - Drive
     - Factor
     - SI unit
   * - Heat
     - Heat
     - 1
     - W/(m K)
   * - Heat
     - Momentum
     - :math:`10^{-6}`
     - kg/(s m K)
   * - Momentum
     - Heat
     - :math:`10^{-6}`
     - kg/(s m K)
   * - Momentum
     - Momentum
     - :math:`10^{-12}`
     - kg s/(m³ K)

Obtaining the thermal conductivity
----------------------------------

For each direction, perform one thermal and :math:`M-1` diffusive driving calculations at the same temperature, composition and density.
Use a weak positive field along a single axis, then average the blocks after equilibration.
Responses give matrix rows and drives give columns.
At zero total momentum the component momentum currents sum to zero.
Use the same :math:`M-1` independent components for rows and columns.

Separate the matrix :math:`L=\Lambda/T^2` into heat (:math:`q`) and independent momentum (:math:`d`) blocks.
The thermal conductivity at zero component mass currents is

.. math::

   \boldsymbol{\kappa}=L^{qq}-L^{qd}(L^{dd})^{-1}L^{dq}.

For general anisotropic transport, these blocks include the Cartesian components obtained from calculations driven along all three axes.
For an isotropic system or a Cartesian direction decoupled from the other directions, the calculation reduces to an :math:`M\times M` matrix for that direction.

For a binary system with decoupled :math:`x` transport, use ``driving_force`` 0 and 1 along :math:`x` and save the outputs separately.
Set ``n_skip`` to the number of equilibration blocks.

.. code-block:: python

   import numpy as np

   n_skip = 100
   thermal = np.loadtxt("onsager_heat.out", ndmin=2)[n_skip:].mean(axis=0)
   diffusive = np.loadtxt("onsager_diffusion.out", ndmin=2)[n_skip:].mean(axis=0)
   Lqq = thermal[0]
   L1q = thermal[3] * 1e-6
   Lq1 = diffusive[0] * 1e-6
   L11 = diffusive[3] * 1e-12
   kappa_xx = Lqq - Lq1 * L1q / L11

The result is in W/(m K).
The conversion factors cancel in this binary expression.
The `Ar-Kr HNEMDEC tutorial <https://github.com/brucefan1983/GPUMD-Tutorials/tree/main/examples/29_thermal_transport_multicomponent_HNEMDEC>`_ provides input files, output data, and a post-processing script that uses this cancellation and also plots running averages of the output blocks.
