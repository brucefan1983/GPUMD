.. _kw_ensemble_ti:

``ensemble`` (TI)
=====================

Run thermodynamic integration at a fixed coupling to a harmonic reference.

Syntax
------

::

  ensemble ti [lambda <value>] temp <T> [tperiod <tau_T>] spring <element> <k> ...

Parameters
----------

* ``lambda`` sets the fraction of the spring force, from 0 (default, original potential) to 1 (harmonic reference).
* Use a positive temperature ``T`` in K and a positive thermostat period ``tau_T`` in steps (default 100).
* End the command with ``spring`` and one element symbol and positive spring constant (eV/Å²) per element.
  Springs are centered on the positions at the start of the run.

.. _ti_output:

Output
------

Each run overwrites ``ti.csv``.
The header ``pe,espring`` is followed by one row per MD step with the original and harmonic potential energies in eV/atom.

Examples
--------

Use 30% spring force and 70% original force::

  ensemble ti lambda 0.3 temp 300 spring Si 6 O 5

Notes
-----

To vary the coupling during a run, use :ref:`ti_spring <kw_ensemble_ti_spring>`.
