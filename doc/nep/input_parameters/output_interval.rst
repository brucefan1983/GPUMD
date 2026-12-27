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

Updates :ref:`loss.out <loss_out>`, the corresponding console output, :ref:`nep.txt <nep_txt>`, :ref:`nep.restart <nep_restart>`, and test-set prediction files.
The ``*_train.out`` prediction files retain their fixed interval of 1000 generations.

Examples
--------

::

  output_interval 100

Notes
-----

See :ref:`save_potential <kw_save_potential>` for numbered snapshots.
