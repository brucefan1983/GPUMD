.. _kw_replicate:
.. index::
   single: replicate (keyword in run.in)

``replicate``
=================

Replicate the simulation cell along its three cell vectors.

Syntax
------

::

  replicate <n_a> <n_b> <n_c>

Parameters
----------

Here, ``n_a``, ``n_b`` and ``n_c`` are the numbers of replicas in the :math:`a`, :math:`b` and :math:`c` directions. They must be positive integers.

Output
------

None.

Examples
--------

Build a :math:`1 \times 2 \times 4` supercell::

   replicate 1 2 4

Notes
-----

* Make ``replicate`` the first command in ``run.in``.
* Each copy retains the atom order, group assignments and any velocities in ``model.xyz``.
  The copy index along :math:`c` varies fastest, followed by :math:`b`, then :math:`a`.
* Use a replication factor of 1 in each nonperiodic direction.
