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

Use an orthogonal cell extending from :math:`x=0` to :math:`x=L_x` along the shock direction.
Set the driving velocity ``vp`` in km/s.

* With ``wall_piston``, atoms initially within ``thickness`` of the left boundary move at ``vp``.
  Those within the same distance of the right boundary stay fixed. The default thickness is 20 Å.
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
