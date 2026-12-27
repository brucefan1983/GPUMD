.. _kw_compute_hessian:
.. index::
   single: compute_hessian (keyword in run.in)

``compute_hessian``
=======================

Compute the analytic Cartesian Hessian at the current positions.
Load a single NEP energy model with :ref:`potential <kw_potential>` first.
Relax the structure separately if needed.

Syntax
------

.. code-block:: text

   compute_hessian analytic [<option> <value> ...]

Parameters
----------

``output <path>``
   Matrix output path. Default: ``hessian.out``.

``output_format dense|sparse``
   Matrix format. Default: ``dense`` (full text matrix). ``sparse`` writes
   Matrix Market coordinate format.

``raw_output <path>``
   Optional matrix before symmetrization, in the selected output format.
   Default: no raw file.

``metadata <path>``
   Optional JSON file containing system information, energy, forces, matrix
   diagnostics and storage format.
   Default: no metadata file. Available with both matrix formats.

``structure_output <path>``
   Optional extended XYZ snapshot containing positions, species, masses,
   and forces. Default: no snapshot. Available with both matrix formats.

Each execution overwrites the selected output files. Choose distinct paths
for all outputs; they must also differ from ``model.xyz``, ``run.in``, and
potential files. On Windows, output paths cannot use NTFS data streams
(such as ``hessian.out::$DATA``). A file-write error terminates the calculation.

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

Atom indices follow the input structure order. The main output is
:math:`(H+H^\mathsf{T})/2`; ``raw_output`` contains the matrix before this
symmetrization. Neither output is mass weighted, and no acoustic sum rule
is imposed. For mode analysis, apply mass weighting separately as
:math:`D_{i\alpha,j\beta}=H_{i\alpha,j\beta}/\sqrt{m_i m_j}`.
The command does not calculate phonon frequencies or eigenvectors.

For periodic systems, contributions from different periodic images of the
same atom are already summed. Neither dense nor sparse output retains
lattice-translation labels. A matrix from a small periodic box therefore
cannot be used directly as translation-resolved real-space force constants
for a phonon dispersion at arbitrary wave vectors. For phonon dispersions,
see :ref:`compute_phonon <kw_compute_phonon>` and its cell-size requirements.

Dense format
^^^^^^^^^^^^

The default ``hessian.out`` begins with ``#`` comment lines describing the
units, ordering, atom count, and result type, followed by one matrix row per
line. Read it with NumPy::

   import numpy as np
   H = np.loadtxt("hessian.out")

.. _hessian_sparse:

Sparse format
^^^^^^^^^^^^^

The Matrix Market file begins with::

   %%MatrixMarket matrix coordinate real general

After ``%`` comment lines, a dimensions line gives ``3N 3N nnz``. The
remaining lines contain ``row column value`` with one-based indices in the
coordinate order above. Both halves of the symmetric matrix are stored;
exactly zero entries are omitted. Read it without converting to dense::

   from scipy.io import mmread
   H = mmread("hessian.mtx").tocsr()

Diagnostics
^^^^^^^^^^^

GPUMD checks the raw matrix for finite entries, symmetry and translational invariance.
On failure, the calculation stops. A finite matrix that fails either of the last two checks can still produce requested raw and metadata files marked ``failed_validation``.
Use these only for diagnosis. Check convergence of the structure separately.

Examples
--------

Write the default dense ``hessian.out`` for the positions in ``model.xyz``::

   potential nep.txt
   compute_hessian analytic

Write a sparse matrix and a structure snapshot::

   potential nep.txt
   compute_hessian analytic output_format sparse output hessian.mtx structure_output hessian.xyz

Also request the raw matrix and diagnostics (valid with either format)::

   potential nep.txt
   compute_hessian analytic raw_output hessian_raw.out metadata hessian.json

.. _hessian_analytic:

Notes
-----

* Supported models are ordinary NEP energy models on a single GPU,
  including their ZBL terms. Temperature-dependent NEP, multiple potentials,
  charge, spin, vdW, and ILP models are unsupported. DFT-D3
  is incompatible with this command anywhere in ``run.in``.
* Neighbor distances, including periodic images, must be at least
  :math:`10^{-6}` Å. Closer neighbors terminate the calculation without
  writing Hessian or diagnostic files.
* Dense storage requires :math:`9N^2` matrix entries. Choose sparse output
  when most entries are zero.
