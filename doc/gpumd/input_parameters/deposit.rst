.. _kw_deposit:
.. index::
   single: deposit (keyword in run.in)

``deposit``
===============

Add atoms at regular intervals during a simulation.
Use a fresh working directory because GPUMD rewrites ``run.in`` and ``model.xyz``, saving the originals as ``run.in.original`` and ``model.xyz.original``.

Syntax
------

::

  deposit <interval> <direction> <hmin> [<hmax>] atom <element> <count> <velocity> [<mass>] ...
  deposit <interval> <direction> <hmin> [<hmax>] file <filename> <velocity>
  deposit <interval> -1 0 file <filename>

Parameters
----------

Use one ``deposit`` and one :ref:`run <kw_run>` in ``run.in``.
The positive integer deposition interval in MD steps must divide the run length.
If ``ensemble`` specifies a temperature ramp, it repeats in each block of ``interval`` steps.

For ``direction`` 0, 1 or 2 (x, y or z), set a positive height ``hmin`` in Å.
To sample heights uniformly, also supply ``hmax >= hmin``.
Give the signed velocity along the selected direction in Å/fs.

* ``atom`` adds a positive integer ``count`` of each element with zero transverse velocity.
  Two cell vectors must be perpendicular to the deposition direction.
  At each sampled height, lateral positions are uniform over the parallelogram spanned by these two vectors.
  Repeat the element symbol, count, velocity and optional mass for each species.
* ``file`` adds all atoms listed in ``filename`` at each deposition.
  Give one row per atom with positions in Å and velocities in Å/fs::

    element x y z vx vy vz [mass]

  For directions 0, 1 and 2, the sampled height and the **required** velocity after the filename replace the corresponding components.
  Use ``-1 0`` to keep all positions and velocities from the file. The zero is a height placeholder. End this form with the filename.

An optional positive mass in Da applies only when :ref:`model.xyz <model_xyz>` contains a mass property.
The default is the standard elemental mass.
For each grouping method, all deposited atoms share a new label one above the original maximum.

Output
------

GPUMD adds atoms before each block of ``interval`` steps and writes the resulting structure to ``deposited_N.xyz`` after the block.
Numbering starts at 1. Each frame includes velocities, plus masses and group labels if present in the input.
If ``model.xyz`` lacks velocities, an extra block runs before the first deposition and produces ``deposited_0.xyz``.

Examples
--------

Deposit 5 H and 5 C atoms every 5000 steps between z = 30 and 40 Å, moving toward decreasing z::

  deposit 5000 2 30 40 atom H 5 -0.1 C 5 -0.1

Place atoms from a file at z = 30 Å with a z velocity of -0.1 Å/fs::

  deposit 10000 2 30 file add_atoms.txt -0.1

Use the positions and velocities in the file unchanged::

  deposit 10000 -1 0 file add_atoms.txt

Notes
-----

Use element symbols supported by the potential. For deposition, limit the atomic properties to ``species``, ``pos``, ``vel``, ``mass`` and ``group``.
