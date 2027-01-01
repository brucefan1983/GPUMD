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

.. _lsqt_dos_out:
.. _lsqt_velocity_out:
.. _lsqt_sigma_out:

Output
------

.. index::
   single: lsqt_dos.out (output file)
   single: lsqt_velocity.out (output file)
   single: lsqt_sigma.out (output file)

Each MD step appends one row to each file, with ``num_energies`` columns equally spaced from ``E_1`` to ``E_2``.

.. list-table::
   :header-rows: 1
   :widths: 31 44 25

   * - File
     - Quantity
     - Unit
   * - ``lsqt_dos.out``
     - Electronic density of states
     - states/(atom eV)
   * - ``lsqt_velocity.out``
     - RMS electron velocity along the selected direction
     - m/s
   * - ``lsqt_sigma.out``
     - Running electrical conductivity :math:`\Sigma(E,t)`
     - S/m

Average the density of states and velocities over equilibrium samples. Exclude energies in band gaps when averaging velocities.
The conductivity uses the full cell volume. Average it at equal correlation times across independent equilibrium runs.

Examples
--------

::

   compute_lsqt x 3000 10001 -8.1 8.1 8.2

Notes
-----

Use an equilibrium trajectory with a fixed time step.
