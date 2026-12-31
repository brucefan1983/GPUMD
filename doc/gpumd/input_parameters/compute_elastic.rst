.. _kw_compute_elastic:
.. index::
   single: compute_elastic (keyword in run.in)

``compute_elastic``
=======================

Compute static elastic constants from the stress response to small strains.
GPUMD relaxes the atomic positions in the reference and strained cells while holding each cell fixed.
For each relaxation, the largest absolute force component must fall below :math:`3 \times 10^{-5}` eV/Å within 1000 steps.

Syntax
------

::

  compute_elastic <strain_value>

Parameters
----------

Use a dimensionless ``strain_value`` in :math:`[0.005, 0.1]`.
We recommend a strain amplitude of 1% (``0.01``).

Output
------

.. _elastic_out:

The ``elastic.out`` file contains a comment header followed by a :math:`6\times6` matrix in units of GPa.
Both rows and columns use the Voigt order :math:`xx, yy, zz, yz, zx, xy`.
Thus, the entry in row :math:`a` and column :math:`b` is :math:`C_{ab}` in this order; for example, row 4, column 4 is :math:`C_{yzyz}`.
GPUMD overwrites ``elastic.out`` only after all relaxations have converged.
It can be read directly with NumPy::

   import numpy as np
   C = np.loadtxt("elastic.out")

Examples
--------

Apply a strain of 1%::

  compute_elastic 0.01

Notes
-----

Load a :ref:`potential <kw_potential>` that provides the full virial tensor.
Use a relaxed reference cell with negligible residual stress, and check convergence with respect to the strain magnitude.
