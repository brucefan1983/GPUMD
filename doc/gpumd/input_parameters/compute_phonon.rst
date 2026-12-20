.. _kw_compute_phonon:
.. index::
   single: compute_phonon (keyword in run.in)

``compute_phonon``
======================

This keyword can be used to compute the phonon dispersions using the finite-displacement method.

Syntax
------

This keyword is used as follows::

  compute_phonon <displacement> [cutoff]

Parameters
----------

* ``displacement`` is the displacement (in units of Å) for calculating the force constants using the finite-displacement method.
* ``cutoff`` (optional) is the cutoff distance (in units of Å) for calculating the second-order force constants.
  If omitted, it defaults to twice the maximum potential cutoff distance, with a minimum value of 8 Å.
  A user-specified cutoff must be positive and is used directly.

Output
------

For a path containing multiple k points, the results are written to the :ref:`D.out output file <D_out>` and the :ref:`omega2.out output file <omega2_out>`.
With a single Gamma point, the output is instead ``eigenvector.out``; see :ref:`eigenvector.in <eigenvector_in>` for its binary format and use in modal analysis.

Examples
--------

For example, the command::

    compute_phonon 0.01

means that one wants to compute the phonon dispersion using a displacement of 0.01 Å and the default force-constant cutoff distance.

To specify a custom force-constant cutoff distance of 6.0 Å, use::

    compute_phonon 0.01 6.0

Notes
-----

This keyword should occur after all the ``potential`` keywords.

For two-body potentials, the force-constant cutoff can be the same as the potential cutoff.
For short-range many-body potentials, it is generally recommended to use twice the potential cutoff.
For potentials with long-range interactions, convergence with respect to the force-constant cutoff should be checked.

The supercell thickness in each periodic direction should be at least twice the force-constant cutoff.

To use this keyword, please make sure the following files have been prepared in the input directory:

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: auto

   * - Input filename
     - Brief description
   * - ``kpoints.in``
     - Specify the :math:`\boldsymbol{k}`-points along the high-symmetry paths

The :ref:`replicate keyword <kw_replicate>` must be the first command in ``run.in``.
Use ``replicate 1 1 1`` when the input cell itself is the desired phonon basis.
