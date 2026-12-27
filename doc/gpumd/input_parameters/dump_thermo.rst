.. _kw_dump_thermo:
.. index::
   single: dump_thermo (keyword in run.in)

``dump_thermo``
===================

Sample global thermodynamic quantities.

Syntax
------

::

  dump_thermo <interval>

Parameters
----------

``interval`` is the number of MD steps between outputs.

Output
------

Global thermodynamic quantities are written to :ref:`thermo.out <thermo_out>`.

Examples
--------

Write a row every 1,000 steps::

  dump_thermo 1000

Notes
-----

Repeat this command before each run that needs this output.
