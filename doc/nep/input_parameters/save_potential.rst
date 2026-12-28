.. _kw_save_potential:
.. index::
   single: save_potential (keyword in nep.in)

``save_potential``
======================

Save numbered model snapshots and optional restart files during training.

Syntax
------

::

  save_potential <interval> <format> <save_restart>

Parameters
----------

* ``interval`` is a positive number of generations (default 100000).
* ``format`` selects short names (0) or names with a timestamp (1, default).
* ``save_restart`` enables numbered restart files (1) or disables them (0, default).

Output
------

Numbered ``.txt`` files are written at common multiples of ``interval`` and :ref:`output_interval <kw_output_interval>`.
If enabled, numbered ``.restart`` files are written every ``interval`` generations.
Choose a multiple of ``output_interval`` to save pairs.

Examples
--------

::

  output_interval 100
  save_potential 150 0 1

Generation 150 produces only ``nep_gen150.restart``.
Generation 300 produces both ``nep_gen300.txt`` and ``nep_gen300.restart``.
Format 1 uses names such as ``nep_y2026_m01_d10_h08_m15_s00_generation300.txt``.

Notes
-----

To resume from a snapshot, copy its restart file to :ref:`nep.restart <nep_restart>` and supply the matching ``nep.txt`` when required.
