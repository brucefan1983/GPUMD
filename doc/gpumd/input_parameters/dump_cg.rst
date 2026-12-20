.. _kw_dump_cg:
.. index::
   single: dump_cg (keyword in run.in)

``dump_cg``
===========

Write instantaneous coarse-grained configurations for NEP-CG training.

Syntax
------

.. code::

   dump_cg <interval> <grouping_method>

Parameters
----------

* ``interval`` is a positive integer giving the output interval in MD steps. It cannot exceed the number of steps in the run.
* ``grouping_method`` is the zero-based index of the grouping method in ``model.xyz`` that defines the beads. Bead labels must be consecutive integers starting at zero.

Provide one bead name per atom in ``bead_name.txt``, in the same order as in ``model.xyz``.
The first atom of each bead determines its name in the output.

Output
------

GPUMD appends one extended XYZ frame to ``train.xyz`` every ``interval`` steps.
For example, ``dump_cg 2 1`` followed by ``run 7`` writes frames at steps 2, 4, and 6.
Each frame contains the instantaneous values at that step.

Each bead position is the center of mass of its atoms, using the minimum image relative to the first atom of the bead.
The bead force is the sum of the forces on those atoms.
The frame header gives the total potential energy and the symmetric virial of the all-atom system.
Each diagonal virial component includes the correction
:math:`(N_\mathrm{atom}-N_\mathrm{bead}) k_\mathrm{B} T_2`, where :math:`T_2` is the final target temperature of the run.
