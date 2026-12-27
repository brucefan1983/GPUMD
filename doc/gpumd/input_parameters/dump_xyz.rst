.. _kw_dump_xyz:
.. index::
   single: dump_xyz (keyword in run.in)

``dump_xyz``
================

Write per-atom data into user-specified file(s) in `extended XYZ format <https://github.com/libAtoms/extxyz>`_.

Runs using :ref:`multi_replica <kw_multi_replica>` use the :ref:`replica trajectory syntax <replica_kw_dump_xyz>` instead of the ordinary MD syntax below.

Syntax
------

.. code::

   dump_xyz <interval> <filename> [group <grouping_method> <group_id>] [precision <single|double>] [split <frames_per_file>] {<property_1> <property_2> ...}

Parameters
----------

* ``interval`` is the output interval (number of steps) of the data.

* ``filename`` is the output file.

  If it ends in ``*``, each frame is written to a separate file, with the star replaced by the step number.

* The optional ``split`` parameter is the maximum number of frames written per XYZ file (a positive integer).
  For example, ``dump_xyz 100 trajectory.xyz split 10000`` writes 10000 frames to ``trajectory_0001.xyz``, then 10000 frames to ``trajectory_0002.xyz``, and so on.
  The final file can contain fewer frames. Existing numbered files are skipped to avoid overwriting data when restarting or issuing another ``run`` command.
  The ``split`` option cannot be used with a filename ending in ``*``.

* The ``group`` option restricts the output to the atoms in group ``group_id`` of grouping method ``grouping_method``.

  Without this option, all atoms are written.

* The ``precision`` option sets the significant digits for atomic data and frame tensors.
  Use ``single`` (default) for nine digits or ``double`` for 17.
  ``Time`` is always written in fs with eight decimal places.

* Then one can write the properties to be output, and the allowed properties include: ``mass``, ``velocity``, ``force``, ``potential``, ``virial``, ``charge``, ``bec``, ``group_labels``, ``spin``, ``mforce``, ``spin_velocity``, ``unwrapped_position``, and ``unwrapped_position_only``.

  ``group_labels`` writes one integer column per grouping method, containing each atom's group label.

* The wrapped positions are included by default.
  The ``unwrapped_position`` option writes both wrapped and unwrapped positions.
  The ``unwrapped_position_only`` option writes only unwrapped positions.
  The ``unwrapped_position`` and ``unwrapped_position_only`` options are mutually exclusive.

Output
------

The selected properties are written in :ref:`extended XYZ format <dump_xyz>`.

Examples
--------

.. code::

    # dump positions every 1000 steps, for the whole system:
    dump_xyz 1000 positions.xyz

    # dump wrapped and unwrapped positions, plus velocities:
    dump_xyz 15 both.xyz unwrapped_position velocity

    # dump only unwrapped positions, plus velocities:
    dump_xyz 15 dump.xyz unwrapped_position_only velocity

    # dump many other quantities every 100 steps, for atoms in group 0 of grouping method 1:
    dump_xyz 100 properties.xyz group 1 0 mass velocity potential force virial

    # dump forces with the full precision of the underlying double-precision values:
    dump_xyz 100 forces.xyz precision double force

    # dump 10000 frames per file, with one frame every 100 steps:
    dump_xyz 100 trajectory.xyz split 10000

    run 1000000

Notes
-----

* Repeat this command before each run that needs this output.
* With no ``split`` option or trailing ``*``, the output file has an appending behavior.
  With ``split``, each run creates new numbered files without overwriting existing chunks.
* Different from many of the other keywords, this keyword is allowed to be invoked multiple times within one run.
* If the potential provides atomic charges, these charges are written.
  Otherwise, the charges specified in ``model.xyz`` via ``charge:R:1`` are written.
* The Born effective charge (:term:`BEC`) is only meaningful for a qNEP model trained with target :term:`BEC`.
* ``spin`` and ``mforce`` require a NEP-spin model and ``spin:R:3`` in ``model.xyz``.
  ``spin_velocity`` additionally requires spin velocities initialized by TSPIN or supplied as ``spin_vel:R:3`` in ``model.xyz``.
  It writes ``spin_vel:R:3`` in :math:`\mu_B/\mathrm{fs}`.
* ``virial`` writes the nine components of the per-atom virial :math:`\mathbf W_i` in eV,
  in row-major order ``xx xy xz yx yy yz zx zy zz``.
  For site energies :math:`U_j` and :math:`\boldsymbol r_{ij}=\boldsymbol r_j-\boldsymbol r_i`, the convention is [Fan2015]_ [Gabourie2021]_

  .. math::

     \mathbf W_i = \sum_{j\ne i} \boldsymbol r_{ij}\otimes
     \frac{\partial U_j}{\partial \boldsymbol r_{ji}}.

  The per-atom tensor can be asymmetric. Use all nine components to reconstruct the heat current.
