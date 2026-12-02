.. _kw_add_indenter:
.. index::
   single: add_indenter (keyword in run.in)

``add_indenter``
================

Apply the repulsive force of a rigid virtual indenter to the atoms during a run.
No explicit indenter atoms or additional interatomic potential are needed.

Syntax
------

::

  add_indenter <K> sphere <cx> <cy> <cz> <R> <sample_interval> <output_interval> <filename> [group <method> <id>] [velocity <vx> <vy> <vz>]
  add_indenter <K> cylinder <axis> <c1> <c2> <R> <sample_interval> <output_interval> <filename> [group <method> <id>] [velocity <v1> <v2>]
  add_indenter <K> plane <axis> <position> <side> <sample_interval> <output_interval> <filename> [group <method> <id>] [velocity <v>]

Parameters
----------

* ``K``: Positive force constant in eV/Å³.
* ``cx``, ``cy``, and ``cz``: Initial Cartesian coordinates of the sphere center, in Å.
* ``R``: Positive radius in Å.
* ``axis``: ``x``, ``y``, or ``z`` for the cylinder axis or plane normal. The cylinder is infinitely long.
* ``c1`` and ``c2``: Coordinates of the cylinder axis in its transverse plane, in Å.
  They are ordered as ``y z`` for axis ``x``, ``x z`` for axis ``y``, and ``x y`` for axis ``z``.
* ``position``: Initial coordinate of the plane along its normal, in Å.
* ``side``: ``lo`` repels atoms on the lower-coordinate side of the plane toward increasing coordinates;
  ``hi`` repels atoms on the higher-coordinate side toward decreasing coordinates.
* ``sample_interval``: Positive integer number of MD steps between samples.
* ``output_interval``: Positive integer number of samples to average for each output row.
  As in :ref:`kw_compute` and :ref:`kw_compute_chunk`, the number of MD steps between output rows is the product of the two intervals.
  Set ``output_interval`` to 1 to output instantaneous values.
* ``filename``: Name of a dedicated output file in the working directory (without a directory path).
  Use a different filename for each indenter in the same run and do not reuse filenames of other input or output files.
* ``group <method> <id>`` (optional): Select a nonempty group defined in :ref:`model.xyz <grouping_methods>`.
  If omitted, the indenter acts on all atoms, including any fixed atoms.
* ``velocity`` (optional): Constant velocity components in Å/fs.
  For a sphere, specify three Cartesian components; for a cylinder, specify two transverse components in the order of ``c1`` and ``c2``;
  for a plane, specify one component along its normal. If omitted, the indenter is stationary.

The optional parameters may appear in either order, at most once each.

Theory
------

The indenter center moves as :math:`\mathbf C(t)=\mathbf C(0)+\mathbf v t`, where :math:`t` is the elapsed physical time within the current run.
For a sphere, define :math:`\mathbf d_i=\mathbf r_i-\mathbf C(t)` and :math:`d_i=|\mathbf d_i|`.
For a cylinder, remove the axial component of :math:`\mathbf d_i` before evaluating its norm.
For both geometries, the penetration is :math:`\delta_i=\max(0,R-d_i)`.
The interaction energy and the additional force are

.. math::

   U_i = \frac{K}{3}\delta_i^3, \qquad
   \mathbf F_i = K\delta_i^2\frac{\mathbf d_i}{d_i}.

The force is zero outside or on the surface.
The direction is undefined at the exact sphere center or cylinder axis; the force is set to zero there and the interaction energy is still evaluated.
Initial configurations and loading rates should avoid deep penetration and these singular geometries.

For a plane normal to coordinate :math:`a`, let :math:`s=+1` for ``lo`` and :math:`s=-1` for ``hi``.
The penetration is :math:`\delta_i=\max(0,-s(r_{ia}-C_a(t)))`.
The energy is the same cubic function of penetration, and :math:`\mathbf F_i=s K\delta_i^2\hat{\mathbf e}_a`.

The reaction force on the indenter is :math:`-\sum_i\mathbf F_i` and its interaction energy is :math:`\sum_i U_i`.
The indenter force is added to the interatomic force before the velocity update, including the initial force evaluation at step zero.

Boundary conditions and ensembles
---------------------------------

The simulation box must be fixed, with a diagonal cell matrix and positive diagonal entries.
The supported classical ensembles are ``nve``, ``nvt_ber``, ``nvt_nhc``, ``nvt_lan``, ``nvt_bdp``, ``nvt_bao``, ``heat_lan``, ``heat_nhc``, and ``heat_bdp``.
Use :ref:`kw_fix` to hold atoms fixed and :ref:`kw_ensemble_heat` with zero temperature difference to thermostat two groups at the same temperature while other mobile atoms evolve freely.
For spheres and cylinders, minimum-image distances are used along periodic directions relevant to the geometry.
The radius must be strictly smaller than half the box length along each such direction.
For cylinders, the axial direction is irrelevant to this condition.
The normal direction of a plane must be nonperiodic.
The indenter coordinates in the output are not wrapped, even when it crosses a periodic boundary.

GPUMD currently rejects runs that combine ``add_indenter`` with ``deform``, ``mc``, ``enhanced_sampling``, ``plumed``,
``compute_hnemd``, ``compute_hnemdec``, or ``compute_hnema``.
NEP-spin potentials are unsupported, including runs with fixed spins.
It is intended for ordinary MD runs, not minimization, deposition, or replica simulations.
The combination with ``deposit`` or ``multi_replica`` is rejected.
Multiple indenters may be specified in one run, provided that their output filenames are distinct.
Each indenter independently contributes forces to its selected atoms; the atomic force includes the sum of all contributions.

Output
------

Each specified output file is appended to, with a comment header for each run and the following nine columns:

.. code-block:: text

  step time(fs) cx(A) cy(A) cz(A) Fx(eV/A) Fy(eV/A) Fz(eV/A) U(eV)

Sampling begins at step ``sample_interval`` of each run, not at step zero.
Each row contains the run-local step number of the last sample in a complete averaging block.
The remaining columns are the arithmetic means of the sampled physical times, indenter coordinates, reaction forces, and interaction energies.
For variable time steps, samples have equal weight, not weights proportional to the time step.
Averaging blocks do not overlap; incomplete blocks at the end of a run are discarded.
Sampling and averaging start anew in each run.
For a plane, the two unused position components are zero; for a cylinder, the axial component is zero.
The force is the force on the indenter, not the force on the atoms.

The indenter energy and virial are not added to the internal material potential energy or virial used by :ref:`kw_dump_thermo` and :ref:`kw_dump_xyz`.
The atomic forces in ``dump_xyz`` include the indenter contribution.
For an NVE run with a stationary indenter and no other external driving, the conserved energy is the sum of the material kinetic energy, material potential energy, and indenter energy (up to integration error).
Use instantaneous outputs at matching steps when checking energy conservation.
For a translating indenter, the power supplied by its prescribed motion is minus the reaction force dotted with its velocity.

Examples
--------

Move a spherical indenter along negative z::

  add_indenter 10 sphere 50 50 100 30 10 10 indent.out group 0 1 velocity 0 0 -0.001

Hold an infinite cylinder along y at a fixed position::

  add_indenter 10 cylinder y 50 100 30 100 1 cylinder.out

Move a plane along negative z, repelling atoms above it downward::

  add_indenter 10 plane z 100 hi 10 10 top.out velocity -0.001

Confine a system between two parallel repulsive planes (z must be nonperiodic)::

  add_indenter 10 plane z 0 lo 10 10 bottom.out
  add_indenter 10 plane z 100 hi 10 10 top.out

To compress the system, specify positive and negative normal velocities for the lower and upper planes, respectively.
These are soft, purely repulsive walls.

Repeat the command before each run that requires an indenter.
For loading, holding, and unloading in separate runs, calculate the final coordinates of the previous run from its initial coordinates, velocity, and actual elapsed time, and use them as the next initial coordinates.
The last averaged output position is not necessarily the final position.
