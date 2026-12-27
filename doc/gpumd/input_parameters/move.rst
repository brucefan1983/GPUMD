.. _kw_move:
.. index::
   single: move (keyword in run.in)

``move``
============

Move an atom group at constant velocity during the current run.

Syntax
------

::

  move [<grouping_method>] <moving_group_id> <vx> <vy> <vz>

Parameters
----------

Select a :ref:`group <grouping_methods>` (default grouping method 0) and give the Cartesian velocity components in Å/fs.
Use :ref:`fix <kw_fix>` for a different group in the same grouping method.

Output
------

None.

Examples
--------

Fix group 0 and move group 1 at 0.001 Å/fs along x, both in grouping method 1::

  ensemble nvt_ber 300 300 100
  fix 1 0
  move 1 1 0.001 0 0
  run 1000000

Notes
-----

Use ``nvt_ber``, ``nvt_nhc``, ``nvt_bdp`` or ``heat_lan``.
Repeat both ``fix`` and ``move`` before each run that needs them.
