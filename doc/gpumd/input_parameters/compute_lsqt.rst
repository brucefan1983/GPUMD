.. _kw_compute_lsqt:
.. index::
   single: compute_lsqt (keyword in run.in)

``compute_lsqt``
====================

Calculate electronic transport using linear-scaling quantum transport (:term:`LSQT`) [Fan2021b]_ coupled to MD [Fan2024]_.
The built-in tight-binding model uses one orbital per carbon atom in graphene.

Syntax
------

::

  compute_lsqt <transport_direction> <num_moments> <num_energies> <E_1> <E_2> <E_max>

Parameters
----------

* ``transport_direction`` selects ``x``, ``y`` or ``z``.
* ``num_moments`` sets the number of Chebyshev moments (100–10000).
* ``num_energies`` sets the number of equally spaced energy points (100–10001) from ``E_1`` to ``E_2`` in eV, with ``E_1 < E_2``.
* ``E_max`` in eV must exceed both endpoint magnitudes.
  Choose it slightly above the largest absolute tight-binding eigenvalue.

Output
------

Each MD step appends one row to :ref:`lsqt_dos.out <lsqt_dos_out>`, :ref:`lsqt_velocity.out <lsqt_velocity_out>` and :ref:`lsqt_sigma.out <lsqt_sigma_out>`.

Examples
--------

::

   compute_lsqt x 3000 10001 -8.1 8.1 8.2

Notes
-----

Use an equilibrium trajectory with a fixed time step.
