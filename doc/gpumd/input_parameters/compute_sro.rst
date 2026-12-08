.. _kw_compute_sro:
.. index::
   single: compute_sro (keyword in run.in)

``compute_sro``
===============

This keyword is used to compute the multi-shell Warren-Cowley chemical short-range order (SRO) parameters for all ordered pairs of species.
It works for both classical :term:`MD` (including hybrid :term:`MC`/:term:`MD`) and :term:`PIMD`.

Syntax
------

This keyword is used as follows::

  compute_sro <interval> <rc_1> [<rc_2> ...]

Parameters
----------

* :attr:`interval` is the sampling interval in :term:`MD` steps. It must be a positive integer not exceeding the number of steps in the current :ref:`run <kw_run>`.
* :attr:`rc_1`, :attr:`rc_2`, ... are strictly increasing positive outer radial cutoffs (in units of Ångstrom) that define :math:`M` coordination shells :math:`(r_{s-1}, r_s]` for :math:`s = 1, \dots, M` with :math:`r_0 = 0` (up to 16 shells).

In every periodic direction, the simulation box thickness must be greater than :math:`2\,r_M` (small boxes with thickness :math:`\le 2\,r_M` are rejected).
Specify ``compute_sro`` before each :ref:`run <kw_run>` that should produce output.
For path-integral runs (:term:`PIMD`, :term:`RPMD`, and :term:`TRPMD`), the calculation uses the positions of bead 0, following :ref:`compute_rdf <kw_compute_rdf>`.

Output
------

The results are written to the :ref:`sro.out <sro_out>` file.
All runtime atom types are included, even when some types have no atoms in a sampled configuration.

Examples
--------

::

   compute_sro 100 2.95 3.80 # Calculate 1NN and 2NN SRO every 100 steps

Notes
-----

Method
^^^^^^

For each sampled configuration and each radial shell :math:`s` covering :math:`r_{s-1} < r \le r_s`, let :math:`n_{ab}^{(s)}` denote the count of ordered center-neighbor pairs of distinct atoms in which the center atom has species :math:`a` and the neighbor atom has species :math:`b`.
The conditional probability of finding a neighbor of species :math:`b` in shell :math:`s` around a center atom of species :math:`a` is

.. math::

   P_{ab}^{(s)} = \frac{n_{ab}^{(s)}}{Z_a^{(s)}}, \qquad Z_a^{(s)} = \sum_{b'} n_{ab'}^{(s)}.

The Warren-Cowley short-range order parameter is defined as

.. math::

   \alpha_{ab}^{(s)} = 1 - \frac{P_{ab}^{(s)}}{c_b},

where :math:`c_b = N_b / N` is the instantaneous atomic fraction of species :math:`b` counted directly from the current atom types at each sampled step, so variable-composition :ref:`mc <kw_mc>` (:attr:`sgc` and :attr:`vcsgc`) runs are normalized using the instantaneous composition.
For hetero-atomic pairs (:math:`a \neq b`), :math:`\alpha_{ab}^{(s)} = 0` corresponds to a random solid solution, :math:`\alpha_{ab}^{(s)} < 0` indicates favored :math:`a`-:math:`b` pairing (chemical ordering), and :math:`\alpha_{ab}^{(s)} > 0` indicates :math:`a`-:math:`b` avoidance (clustering or phase separation).
When :math:`N_a = 0`, :math:`N_b = 0`, or :math:`Z_a^{(s)} = 0`, the corresponding entry is written as ``nan``.
