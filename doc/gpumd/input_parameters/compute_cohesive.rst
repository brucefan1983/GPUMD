.. _kw_compute_cohesive:
.. index::
   single: compute_cohesive (keyword in run.in)

``compute_cohesive``
========================

Compute a cohesive energy curve.
At each scaling factor, FIRE relaxes the atomic positions in the fixed, scaled cell.
The maximum absolute Cartesian force component must fall below :math:`3 \times 10^{-5}` eV/Å within 1000 FIRE updates.

Syntax
------

::

  compute_cohesive <e1> <e2> <direction>

Parameters
----------

``e1`` is the positive initial box-scaling factor, and
``e2`` is the upper target factor, which must be larger than ``e1``.
``direction`` takes values from 0 to 6, selecting the cell vectors a, b, c, ab, bc, ca, and abc, respectively.
For an axis-aligned orthogonal cell, these correspond to the x, y, z, xy, yz, zx, and xyz directions.
Only ``direction=6`` scales the cell isotropically.

The scaling factors are :math:`e_1+0.001n`, with :math:`n=0,\ldots,\operatorname{round}[1000(e_2-e_1)]`.
Each point starts from the cell and atomic positions present when the keyword is read.
The scan leaves the original cell and positions unchanged.

.. _cohesive_out:

Output
------

.. index::
   single: cohesive.out (output file)

GPUMD overwrites ``cohesive.out`` only after all points have converged.
If a relaxation fails, the calculation stops and any existing file is preserved.
Column 1 gives the scaling factor and column 2 gives the total potential energy in eV after relaxation at that scale.
For the energy per atom, divide column 2 by the number of atoms.

Examples
--------

Scale the first cell vector from 0.9 to 1.2 at 301 points::

  compute_cohesive 0.9 1.2 0

Notes
-----

Load the :ref:`potential <kw_potential>` first.
