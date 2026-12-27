.. _kw_dump_polarizability:
.. index::
   single: dump_polarizability (keyword in run.in)

``dump_polarizability``
===========================

Predict the polarizability during MD using a response model independent of the potential driving the simulation.

Syntax
------

.. code::

   dump_polarizability <interval> <nep_file>

Parameters
----------

``interval`` is the positive number of MD steps between predictions.

``nep_file`` is a :ref:`NEP model file <nep_txt>` with ``model nep_polarizability``.

Output
------

The time step and predicted polarizability are written to :ref:`polarizability.out <gpumd_polarizability_out>`.

Examples
--------

Predict the polarizability every 100 steps::

   dump_polarizability 100 nep_polarizability.txt

Notes
-----

* Repeat this command before each run that needs it.
