.. _kw_output_interval:
.. index::
   single: output_interval (keyword in nep.in)

``output_interval``
========================

Set the number of generations between updates of the model and training report.

Syntax
------

::

  output_interval <number_of_generations>

Parameters
----------

Give a positive integer (default 100).

Output
------

At each complete interval, ``nep`` updates :ref:`loss.out <loss_out>`, the console report, :ref:`nep.txt <nep_txt>`, :ref:`nep.restart <nep_restart>`, and test-set prediction files.
The ``*_train.out`` prediction files retain their fixed interval of 1000 generations.

Examples
--------

With these settings, the last update of ``nep.txt`` and ``nep.restart`` is at generation 200::

  generation 250
  output_interval 100

Notes
-----

To save the final generation, set :ref:`generation <kw_generation>` to a multiple of ``output_interval``.
See :ref:`save_potential <kw_save_potential>` for numbered snapshots.
