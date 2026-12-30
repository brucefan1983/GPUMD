.. _kw_compute_phonon:
.. index::
   single: compute_phonon (keyword in run.in)

``compute_phonon``
======================

Compute phonon modes or a dispersion by finite displacements.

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

.. index::
   single: kpoints.in

.. _kpoints_in:

``kpoints.in``
^^^^^^^^^^^^^^

Give one point per line as ``k_x k_y k_z label``, using fractional coordinates in the reciprocal basis of the cell before replication.
For a single :math:`\Gamma` point, write ``0 0 0 G``.
For a dispersion, give at least two points per path and separate disconnected paths with a blank line.
Each segment is divided into 100 equal intervals.

.. _phonon_output:

Output
------

* Single :math:`\Gamma` point — ``eigenvector.out`` in the binary :ref:`eigenvector.in <eigenvector_in>` format.
* Dispersion path — dynamical matrices in :ref:`D.out <D_out>` and squared angular frequencies in :ref:`omega2.out <omega2_out>`.

Examples
--------

Start ``run.in`` with :ref:`replicate <kw_replicate>`.
This example uses the `Si Tersoff potential <https://github.com/brucefan1983/GPUMD/blob/master/potentials/tersoff/Si_Tersoff_1989.txt>`_ and a displacement of 0.005 Å.

::

   replicate 6 6 6
   potential Si_Tersoff_1989.txt
   compute_phonon 0.005

For two disconnected paths, use this ``kpoints.in`` file::

   0 0 0 G
   0.5 0 0.5 X

   0.375 0.375 0.75 K
   0 0 0 G

This gives 201 points. The path length excludes the gap between X and K.
The first point after X is 1% of the way from K to G.

Notes
-----

* The atoms in ``model.xyz`` define the basis. Use ``replicate 1 1 1`` for the full input cell without replication.
* Choose a supercell at least twice as thick as the force-constant cutoff in each periodic direction.
  For pair potentials the potential cutoff may suffice. For short-range many-body potentials use twice that cutoff.
  For :ref:`DFT-D3 <kw_dftd3>` and other long-range interactions, set ``cutoff`` explicitly and check convergence.
