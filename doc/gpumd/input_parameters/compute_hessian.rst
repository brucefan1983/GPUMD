.. _kw_compute_hessian:
.. index::
   single: compute_hessian (keyword in run.in)

``compute_hessian``
=======================

Compute the analytic Cartesian Hessian at the current positions.
Use a single standard NEP energy model on one GPU, optionally with ZBL.
Relax the structure separately if needed.

Syntax
------

.. code-block:: text

   compute_hessian analytic [<option> <value> ...]

Parameters
----------

* ``output <path>`` sets the main matrix file (default ``hessian.out``).
* ``output_format dense|sparse`` selects a full text matrix (default) or Matrix Market coordinate format.
* ``raw_output <path>`` also writes the matrix before symmetrization in the selected format.
* ``metadata <path>`` saves system information, energy, forces and matrix diagnostics in JSON.
* ``structure_output <path>`` saves positions, species, masses and forces in extended XYZ format.

Each calculation overwrites the requested files. Use distinct paths for all input and output files.

.. _hessian_out:

Output
------

Matrix definition
^^^^^^^^^^^^^^^^^

For :math:`N` atoms, the Hessian is a :math:`3N\times3N` matrix:

.. math::

   H_{i\alpha,j\beta}
   = -\frac{\partial F_{i\alpha}}{\partial R_{j\beta}}
   = \frac{\partial^2 E}{\partial R_{i\alpha}\partial R_{j\beta}}.

Its units are :math:`\mathrm{eV}/\text{\AA}^2`. Rows and columns use the
coordinate order

.. math::

   x_0,\ldots,x_{N-1},y_0,\ldots,y_{N-1},z_0,\ldots,z_{N-1}.

Atoms follow the input order. The main file contains :math:`(H+H^\mathsf{T})/2`.
The main and raw matrices are unweighted, with no acoustic sum rule imposed.
For mode analysis, apply mass weighting as :math:`D_{i\alpha,j\beta}=H_{i\alpha,j\beta}/\sqrt{m_i m_j}`.

The matrix sums contributions from all periodic images of each atom.
For phonon dispersions, use :ref:`compute_phonon <kw_compute_phonon>`.

Dense format
^^^^^^^^^^^^

The default ``hessian.out`` contains a comment header followed by one matrix row per line.
Read it with NumPy::

   import numpy as np
   H = np.loadtxt("hessian.out")

.. _hessian_sparse:

Sparse format
^^^^^^^^^^^^^

The Matrix Market file gives the dimensions ``3N 3N nnz`` after the header.
Each subsequent line gives ``row column value`` with one-based indices.
The file contains all nonzero entries, including both halves of a symmetric matrix.
Read it with SciPy::

   from scipy.io import mmread
   H = mmread("hessian.mtx").tocsr()

Examples
--------

Write the default dense ``hessian.out`` for the positions in ``model.xyz``::

   potential nep.txt
   compute_hessian analytic

Write a sparse matrix and a structure snapshot::

   potential nep.txt
   compute_hessian analytic output_format sparse output hessian.mtx structure_output hessian.xyz

Also request the raw matrix and diagnostics::

   potential nep.txt
   compute_hessian analytic raw_output hessian_raw.out metadata hessian.json

.. _hessian_analytic:

Notes
-----

Dense storage requires :math:`9N^2` entries. Choose sparse output when most entries are zero.
