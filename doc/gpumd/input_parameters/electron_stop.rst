.. _kw_electron_stop:
.. index::
   single: electron_stop (keyword in run.in)

``electron_stop``
=====================

Apply electronic stopping forces to energetic atoms, for example in radiation damage simulations.

Syntax
------

::

  electron_stop <file>

Parameters
----------

Start the stopping power table with ``N E_min E_max``.
Use at least two points and kinetic energies in eV with ``0 < E_min < E_max``.
Supply ``N`` rows of stopping powers in eV/Å at equally spaced energies from ``E_min`` to ``E_max``.

Give one column per species in potential file order.
For a compacted multi-element NEP, use only active species in the atom type order printed at initialization.

Output
------

The log reports the cumulative energy loss in eV at the end of the run.

Examples
--------

::

  electron_stop my_stopping_power.txt

Notes
-----

GPUMD interpolates the stopping power linearly inside the tabulated range and applies a force opposing the velocity.
It removes the mean stopping force to preserve total momentum.
