.. _kw_kspace:
.. index::
   single: kspace (keyword in run.in)

``kspace``
==============

Choose how to compute reciprocal-space charge and dispersion contributions in :ref:`long-range NEP models <nep_long_range_models>`.

Syntax
------

::

  kspace ewald
  kspace pppm [spacing]

Parameters
----------

The default method is ``pppm`` (particle-particle particle-mesh).
Its optional ``spacing`` parameter sets the maximum mesh spacing in Å
along each cell vector (allowed range: 0.2 to 2.0, inclusive).
Smaller values give finer meshes at a higher computational cost.

The default spacing is :math:`\min(1, r_c^R/6)` Å,
where :math:`r_c^R` is the largest radial cutoff stored in the full model, in Å.
GPUMD grows the mesh as needed when the cell changes. The mesh does not shrink, so the actual spacing can be smaller than requested.

Output
------

With ``pppm``, GPUMD prints the mesh at the first force evaluation.
For models with charges, it also prints an estimate of the root-mean-square error of the charge contribution to the PPPM forces relative to the Ewald sum [Deserno1998]_.
This estimate uses the charges of that step and assumes that they are randomly distributed.
For a crystal, the actual error can be smaller by an order of magnitude or more.

Examples
--------

To use Ewald::

   kspace ewald

Request a maximum PPPM spacing of 1.5 Å::

   kspace pppm 1.5

Notes
-----

Specify ``kspace`` at most once in ``run.in``.
The setting applies to every ``run``, wherever the line appears in ``run.in``.
For neutral qNEP slabs with ``pbc="T T F"``, both methods use the three-dimensional reciprocal-space sum with the Yeh--Berkowitz electrostatic correction (see :ref:`long-range NEP models <nep_long_range_models>`).
