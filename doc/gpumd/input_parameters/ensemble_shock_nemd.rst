.. _kw_ensemble_shock_nemd:

``ensemble`` (NEMD shock methods)
=====================================

Drive a shock along x with a moving layer of atoms (``wall_piston``), a reflecting wall (``wall_mirror``) or a softer harmonic wall (``wall_harmonic``).
Keep x periodic. GPUMD adds a vacuum layer and a second wall on the opposite side.

Syntax
------

::

  ensemble wall_piston vp <vp> [thickness <thickness>]
  ensemble wall_mirror vp <vp>
  ensemble wall_harmonic vp <vp> [k <k>]

Parameters
----------

``vp`` is the piston velocity in km/s for all three methods.
For ``wall_piston``, ``thickness`` is the wall thickness in Å (default 20).
For ``wall_harmonic``, ``k`` is the harmonic-wall strength in eV/Å² (default 10).

Output
------

None.

Examples
--------

::

  ensemble wall_piston vp 2 thickness 20

Notes
-----

Use :ref:`dump_shock_nemd <kw_dump_shock_nemd>` to record spatial profiles.
