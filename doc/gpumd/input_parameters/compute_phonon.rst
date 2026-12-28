.. _kw_compute_phonon:
.. index::
   single: compute_phonon (keyword in run.in)

``compute_phonon``
======================

Compute phonon modes or a dispersion by finite displacements.
Supply the wave vectors in :ref:`kpoints.in <kpoints_in>`.

Syntax
------

::

  compute_phonon <displacement> [<cutoff>]

Parameters
----------

* ``displacement`` is a positive displacement in Å.
* ``cutoff`` is the positive force-constant cutoff in Å.
  The default is twice the largest potential cutoff, with a minimum of 8 Å.
  An explicit value overrides this minimum.

Output
------

* Single :math:`\Gamma` point — ``eigenvector.out`` in the binary :ref:`eigenvector.in <eigenvector_in>` format.
* Dispersion path — dynamical matrices in :ref:`D.out <D_out>` and squared angular frequencies in :ref:`omega2.out <omega2_out>`.

Examples
--------

Use a displacement of 0.01 Å and a force-constant cutoff of 6 Å::

   compute_phonon 0.01 6

Notes
-----

* Start ``run.in`` with :ref:`replicate <kw_replicate>` and load the potential before ``compute_phonon``.
  The atoms in ``model.xyz`` define the basis. Use ``replicate 1 1 1`` for the full input cell without replication.
* Choose a supercell at least twice as thick as the force-constant cutoff in each periodic direction.
  For pair potentials the potential cutoff may suffice. For short-range many-body potentials use twice that cutoff.
  For :ref:`DFT-D3 <kw_dftd3>` and other long-range interactions, set ``cutoff`` explicitly and check convergence.
