.. _kw_compute_sro:
.. index::
   single: compute_sro (keyword in run.in)

``compute_sro``
===============

Calculate Warren-Cowley short-range order (SRO) for every ordered species pair in one or more coordination shells.

Syntax
------

::

  compute_sro <interval> <rc_1> [<rc_2> ...]

Parameters
----------

* ``interval`` is the number of MD steps between samples, from 1 to the run length.
* Supply up to 16 strictly increasing positive outer radii in Å.
  Shell :math:`s` covers :math:`r_{s-1} < r \le r_s`, with :math:`r_0=0`.

Each periodic box thickness must exceed twice the largest radius.
Path-integral runs use bead 0.

.. _sro_out:

Output
------

.. index::
   single: sro.out (output file)

Each run appends two ``#`` lines with shell cutoffs in Å and column names to ``sro.out``, followed by one row per shell at each sampled step.
The first two columns give the MD step and the shell index (starting at 1).
The remaining columns give SRO parameters for all ordered pairs in atom type order, including like pairs and types with no atoms.

Examples
--------

Sample the first two shells every 100 steps::

   compute_sro 100 2.95 3.80

Notes
-----

Let :math:`n_{ab}` count ordered pairs of distinct atoms with center species :math:`a` and neighbor species :math:`b` in a given shell.
The SRO parameter uses the instantaneous atomic fraction :math:`c_b = N_b/N`, including in variable-composition :ref:`MC <kw_mc>` runs.

.. math::

   \alpha_{ab}=1-\frac{n_{ab}}{c_b\sum_{b'} n_{ab'}}.

For unlike species, zero corresponds to random mixing, negative values indicate preferential pairing and positive values indicate avoidance.
An absent species or empty shell around all centers of species :math:`a` gives ``nan``.
