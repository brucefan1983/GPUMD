.. _kw_compute_dxa:
.. index::
   single: compute_dxa (keyword in run.in)

``compute_dxa``
===============

Identify dislocation lines by the dislocation extraction algorithm [Stukowski2012]_ at the end of each sampling step.
The action uses the current Cartesian positions, full simulation cell and periodic
boundary flags. The selected reference lattice applies to the entire system.

The numerical implementation follows the OVITO DXA source at commit
``5c2fa55c53ec99564b572ae25406bdc491523de9``. GPUMD's usual CUDA build
includes the command. The host stages coordinates and topology between kernels.
The GPU constructs the Delaunay mesh, traces Burgers circuits and measures the
resulting lines. Some order-dependent stages run serially on the device.

Syntax
------

.. code::

   compute_dxa <interval> <lattice> [<trial> <stretch> <only_perfect> <smoothing> <spacing>]

Parameters
----------

``interval`` is the number of MD steps between samples. The first sample occurs at step
``interval`` in each run. Supported lattices are ``fcc``, ``hcp``, ``bcc``,
``cubic_diamond``, and ``hexagonal_diamond``.

Supply all five optional values to change the defaults of ``14 9 0 1 2.5``.
``trial`` is the maximum trial Burgers circuit length in edges (minimum 3).
``stretch`` is the nonnegative circuit stretch allowance in edges.
Set ``only_perfect`` to 1 to restrict identification to perfect dislocations.
``smoothing`` sets the number of line smoothing iterations. The nonnegative line
point spacing ``spacing`` controls coarsening in the DXA core-size units. Zero
disables coarsening. Set both ``smoothing`` and ``spacing`` to zero to measure the raw lines.

Example
-------

.. code::

   compute_dxa 100 fcc
   dump_xyz 100 dxa_frame.xyz.* precision double

For a comparison with OVITO, use the coordinates, cell and periodic boundary
conditions from the same sampled frame as the statistics in :ref:`dxa.out <dxa_out>`.
Select the same reference lattice and DXA settings in both programs. The
default nine-digit XYZ precision can perturb coordinates. The option ``precision double``
writes 17 significant digits. Reissue the action before each new ``run`` where
sampling is needed.
