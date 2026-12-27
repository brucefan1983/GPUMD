.. _kw_correct_velocity:
.. index::
   single: correct_velocity (keyword in run.in)

``correct_velocity``
========================

Remove linear and angular momenta at regular intervals.

Syntax
------

::

  correct_velocity <interval> [<group_method>]

Parameters
----------

Use an integer interval of at least 10 MD steps. A typical range is 10 to 100.
By default the correction applies to the whole system.
Specify a :ref:`grouping method <grouping_methods>` to correct each group independently.

Output
------

None.

Examples
--------

Correct the whole system before steps 1, 11, 21 and so on::

  correct_velocity 10

Correct each group of grouping method 3 every 50 steps::

  correct_velocity 50 3

Notes
-----

The first correction precedes the first integration step.
Repeat this command before each run that needs it.
