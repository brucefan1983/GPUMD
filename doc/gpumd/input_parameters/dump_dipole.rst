.. _kw_dump_dipole:
.. index::
   single: dump_dipole (keyword in run.in)

``dump_dipole``
===================

Predict the dipole during MD using a response model independent of the potential driving the simulation.

Syntax
------

.. code::

   dump_dipole <interval> <nep_file>

Parameters
----------

``interval`` is the positive number of MD steps between predictions.

``nep_file`` is a :ref:`NEP model file <nep_txt>` with ``model nep_dipole``.

.. _gpumd_dipole_out:

Output
------

.. index::
   single: dipole.out (output file)

Each run appends a ``#`` header and one row per sample to ``dipole.out``::

   step dipole_x dipole_y dipole_z

The step index starts at zero within each run, so an interval of 100 gives 99 as the first value.
The dipole components are sums over all atoms in the units used to train the response model.

Examples
--------

Predict the dipole every 100 steps::

   dump_dipole 100 nep_dipole.txt

Notes
-----

None.
