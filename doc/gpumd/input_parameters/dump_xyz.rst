.. _kw_dump_xyz:
.. index::
   single: dump_xyz (keyword in run.in)

``dump_xyz``
================

Write trajectories in extended XYZ format.

For :ref:`multi_replica <kw_multi_replica>`, use the :ref:`replica trajectory syntax <replica_kw_dump_xyz>`.

Syntax
------

.. code::

   dump_xyz <interval> <filename> [<options> ...] [<properties> ...]

Parameters
----------

Write one frame to ``filename`` every ``interval`` MD steps (positive integer).
Use distinct paths for multiple trajectories in one run.

* ``group <grouping_method> <group_id>`` restricts the atom list to a :ref:`group <grouping_methods>` (default all atoms).
* ``precision single`` (default) and ``precision double`` give nine and 17 significant digits for atomic data and frame tensors.
  ``Time`` is always in fs with eight decimal places.
* ``split <frames_per_file>`` sets a positive maximum number of frames per file.
  Use an ordinary filename with this option.

Choose any of ``mass``, ``velocity``, ``force``, ``potential``, ``virial``, ``charge``, ``bec``, ``group_labels``, ``spin``, ``mforce`` and ``spin_velocity``.
Positions are wrapped by default. Choose either ``unwrapped_position`` for both representations or ``unwrapped_position_only`` for unwrapped positions alone.

.. _dump_xyz_writing:

Output
------

See :ref:`dump.xyz <dump_xyz>` for fields and units.

* Ordinary filename — append frames to the file.
* Trailing ``*`` — replace the star with the step number in the current run and write one file per frame.
  Step numbers restart with each run, so using the same prefix can overwrite earlier frames.
* ``split`` — create numbered files such as ``trajectory_0001.xyz`` and ``trajectory_0002.xyz`` for ``trajectory.xyz``.
  Existing numbers are skipped. The last file may be shorter.

Examples
--------

Write both position representations and velocities every 15 steps::

   dump_xyz 15 both.xyz unwrapped_position velocity

Write up to 10,000 frames per file for group 0 of method 1::

   dump_xyz 100 trajectory.xyz group 1 0 split 10000 force potential virial

Notes
-----

* ``charge`` uses the model charges when available, otherwise the charges in :ref:`model.xyz <model_xyz>`.
  ``bec`` requires qNEP. For meaningful :term:`BEC` values, use a model trained and validated for this target.
* ``spin`` and ``mforce`` require a NEP-spin model and ``spin:R:3`` in ``model.xyz``.
  ``spin_velocity`` additionally requires spin velocities initialized by TSPIN or supplied as ``spin_vel:R:3`` in ``model.xyz``.
