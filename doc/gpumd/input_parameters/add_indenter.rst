.. _kw_add_indenter:
.. index::
   single: add_indenter (keyword in run.in)

``add_indenter``
================

Apply a repulsive virtual sphere, infinite cylinder or plane during dynamics.

Syntax
------

::

  add_indenter <K> sphere <cx> <cy> <cz> <R> <sample> <output> <filename> [group <method> <id>] [velocity <vx> <vy> <vz>]
  add_indenter <K> cylinder <axis> <c1> <c2> <R> <sample> <output> <filename> [group <method> <id>] [velocity <v1> <v2>]
  add_indenter <K> plane <axis> <position> <side> <sample> <output> <filename> [group <method> <id>] [velocity <v>]

Parameters
----------

Give positive stiffness ``K`` in eV/Å³, positions and positive radius ``R`` in Å, and constant velocity components in Å/fs (default zero).

* For a sphere, give the Cartesian center and velocity.
* For a cylinder, give the axis and two transverse coordinates. Both coordinates and velocities follow the order ``y z`` for x, ``x z`` for y and ``x y`` for z.
* For a plane, give its normal axis, position and side. ``lo`` pushes atoms below the plane toward increasing coordinates. ``hi`` pushes atoms above it toward decreasing coordinates. Velocity is along the normal.
* Set ``sample`` to the positive number of MD steps between samples and ``output`` to the positive number of samples per average. Use ``output`` = 1 for instantaneous data.
* Use a distinct ``filename`` in the working directory for each indenter, without a directory path. Avoid names used by other files.
* By default all atoms participate, including fixed atoms. Use ``group`` to select a nonempty :ref:`group <grouping_methods>`. You can give ``group`` and ``velocity`` once each in either order. Forces from multiple indenters add.

For penetration depth :math:`\delta`, the repulsive force has magnitude :math:`K\delta^2` and the interaction energy is :math:`K\delta^3/3`.
For a sphere or cylinder, penetration is the depth inside the surface measured radially. For a plane, use the distance on the repelled side.
Avoid placing atoms at the exact sphere center or cylinder axis, where the force is set to zero.

Boundary conditions and ensembles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use a fixed, axis-aligned orthogonal box with positive lengths.
For spheres and cylinders, minimum-image distances apply along periodic directions.
Use a radius smaller than half each relevant periodic length, excluding the cylinder axis.
A plane requires a nonperiodic normal direction.

Choose ``nve``, ``nvt_ber``, ``nvt_nhc``, ``nvt_lan``, ``nvt_bdp``, ``nvt_bao``, ``heat_lan``, ``heat_nhc`` or ``heat_bdp``.
Use :ref:`fix <kw_fix>` for fixed atoms.
This command is incompatible with NEP-spin, ``deform``, ``mc``, ``enhanced_sampling``, ``plumed``, ``compute_hnemd``, ``compute_hnemdec``, ``compute_hnema``, ``deposit`` and ``multi_replica``.

Output
------

Each run appends a comment header and nine columns::

  step time(fs) cx(A) cy(A) cz(A) Fx(eV/A) Fy(eV/A) Fz(eV/A) U(eV)

Sampling starts after ``sample`` steps in each run. Each row covers a separate block of ``output`` samples.
``step`` is the last step of the block. The other columns are arithmetic means with equal sample weights, even for variable time steps.
Incomplete blocks are discarded.
Coordinates are unwrapped, with unused components set to zero.
The reaction force on the indenter is the negative sum of its forces on the atoms.

:ref:`dump_xyz <kw_dump_xyz>` includes the indenter force. The material potential energy and virial in ``dump_xyz`` and :ref:`dump_thermo <kw_dump_thermo>` exclude indenter contributions.
For an otherwise undriven NVE run with a stationary indenter, check energy conservation by adding ``U`` to the material kinetic and potential energies at matching steps using instantaneous outputs.
For a moving indenter, the supplied power is :math:`-\mathbf F_{\rm reaction}\cdot\mathbf v`.

Examples
--------

Move a sphere along negative z::

  add_indenter 10 sphere 50 50 100 30 10 10 indent.out group 0 1 velocity 0 0 -0.001

Hold a cylinder parallel to y::

  add_indenter 10 cylinder y 50 100 30 100 1 cylinder.out

Compress between planes along nonperiodic z::

  add_indenter 10 plane z 0 lo 10 10 bottom.out velocity 0.001
  add_indenter 10 plane z 100 hi 10 10 top.out velocity -0.001

Notes
-----

Repeat the command before each run. For successive loading stages, calculate the next initial position as :math:`\mathbf C(0)+\mathbf v t` using the actual elapsed time of the previous run.
The last averaged position may differ from this endpoint.
