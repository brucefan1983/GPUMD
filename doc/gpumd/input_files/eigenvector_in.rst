.. _eigenvector_in:
.. index::
   single: gpumd input files; Eigenvectors
   single: eigenvector.in

Modal eigenvectors (``eigenvector.in``)
---------------------------------------

The ``eigenvector.in`` file supplies the normal modes used by :ref:`compute_gkma <kw_compute_gkma>` and :ref:`compute_hnema <kw_compute_hnema>`.
It is a binary file of native 32-bit floating-point values, with no text header or record markers.

File format
^^^^^^^^^^^

For :math:`N` participating atoms, the file contains all :math:`3N` modes in the following order:

1. The :math:`3N` eigenvalues :math:`\omega_n^2`, in ascending order, in units of ps\ :sup:`-2`.
   For a positive eigenvalue, the frequency in THz is :math:`f_n=\sqrt{\omega_n^2}/(2\pi)`.
   Negative eigenvalues correspond to imaginary frequencies.
2. For each mode, the :math:`N` eigenvector components in the :math:`x` direction, followed by the :math:`N` components in the :math:`y` direction and then the :math:`N` components in the :math:`z` direction.

The file size is :math:`4(3N+9N^2)` bytes.
Store the orthonormal eigenvectors of the mass-weighted dynamical matrix without additional mass factors.
Match the atom order and masses to the MD simulation.
With ``atom_range``, prepare the file for only the selected atoms in their original order.
The one-based indices ``first_mode`` and ``last_mode`` select an inclusive range from the full set of :math:`3N` modes.

Generating the file
^^^^^^^^^^^^^^^^^^^

For all-atom analysis, use the complete MD cell as the basis for :ref:`compute_phonon <kw_compute_phonon>` with the same potential.
If ``model.xyz`` already contains the full cell, start ``run.in`` with ``replicate 1 1 1``.
Specify a single Gamma point in ``kpoints.in``::

   0 0 0 G

In this case, ``compute_phonon`` writes ``eigenvector.out`` in the required binary format.
Copy it to the modal-analysis input filename::

   cp eigenvector.out eigenvector.in
