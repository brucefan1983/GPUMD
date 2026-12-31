.. _kw_compute_elastic:
.. index::
   single: compute_elastic (keyword in run.in)

``compute_elastic``
=======================

Compute static, relaxed-ion elastic constants by central differences of the first Piola–Kirchhoff stress.
GPUMD relaxes the reference structure and then applies a positive and a negative deformation in each of six directions.
Each relaxation uses FIRE with fixed cell vectors.

Syntax
------

::

  compute_elastic <strain_value>

Parameters
----------

Use a dimensionless ``strain_value`` in :math:`[0.005, 0.1]`.
We recommend a strain amplitude of 1% (``0.01``).
Each deformation changes a single component of the identity deformation gradient by :math:`\pm` the specified value.
For example, the :math:`xy` deformation changes :math:`F_{xy}` while keeping :math:`F_{yx}=0`.

Output
------

.. _elastic_out:

The ``elastic.out`` file contains a comment header followed by a :math:`6\times6` matrix in units of GPa.
Both rows and columns use the Voigt order :math:`xx, yy, zz, yz, zx, xy`.
Thus, the entry in row :math:`a` and column :math:`b` is :math:`C_{ab}` in this order; for example, row 4, column 4 is :math:`C_{yzyz}`.
GPUMD reports the maximum absolute difference between transposed entries before averaging them.
A successful calculation overwrites the file with the symmetric matrix.
It can be read directly with NumPy::

   import numpy as np
   C = np.loadtxt("elastic.out")

Examples
--------

Apply a strain of 1%::

  compute_elastic 0.01

Notes
-----

Load the :ref:`potential <kw_potential>` first and use a model that supplies the full static virial.
GPUMD reports the largest absolute reference stress component in GPa.
The maximum absolute Cartesian force component must fall below :math:`3 \times 10^{-5}` eV/Å within 1000 FIRE updates at every point.
If a relaxation fails, the calculation stops without writing a new matrix.
Use a relaxed reference cell with negligible residual stress, and check convergence with respect to the strain magnitude.
