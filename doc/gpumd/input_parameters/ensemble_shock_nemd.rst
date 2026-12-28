.. _kw_ensemble_shock_nemd:

``ensemble`` (NEMD shock methods)
=====================================

Drive a shock along x with a moving layer of atoms, a reflecting wall or a harmonic wall.

Syntax
------

::

  ensemble wall_piston vp <vp> [thickness <thickness>]
  ensemble wall_mirror vp <vp>
  ensemble wall_harmonic vp <vp> [k <k>]

Parameters
----------

Set the driving velocity ``vp`` in km/s. GPUMD selects the wall layers from the atomic positions at the start of the run.

* With ``wall_piston``, the left layer moves at ``vp`` and the right layer stays fixed.
  ``thickness`` sets the width of both layers in Å (default 20).
* With ``wall_mirror`` or ``wall_harmonic``, the moving wall starts at :math:`x=0` and atoms initially within 20 Å of the right boundary stay fixed.
  ``wall_mirror`` reflects atoms in the wall's rest frame. For ``wall_harmonic``, set the spring constant ``k`` in eV/Å² (default 10).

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
