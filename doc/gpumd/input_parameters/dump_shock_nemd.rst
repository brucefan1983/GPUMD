.. _kw_dump_shock_nemd:
.. index::
   single: dump_shock_nemd (keyword in run.in)

``dump_shock_nemd``
=======================

Record profiles along x in :ref:`shock simulations with moving walls <kw_ensemble_shock_nemd>`.

Syntax
------

::

  dump_shock_nemd interval <steps> [bin_size <width>]

Parameters
----------

Set a positive integer output interval in MD steps and a positive bin width in Å (default 10).

Output
------

.. _shock_nemd_hist_out:

Each run overwrites the following files. Each row gives one profile along x, starting at :math:`x=0`.
For a cell of length :math:`L_x` and bin width :math:`\Delta x`, each row has :math:`\lfloor L_x/\Delta x\rfloor+1` columns.
Pressure and density use the same volume :math:`\Delta x L_y L_z` for every bin.

* ``temperature_hist.txt``: temperature in K after subtracting each bin's center-of-mass velocity. Empty bins report zero.
* ``pxx_hist.txt``: :math:`P_{xx}` in GPa.
* ``pyy_hist.txt``: :math:`P_{yy}` in GPa.
* ``pzz_hist.txt``: :math:`P_{zz}` in GPa.
* ``density_hist.txt``: mass density in g/cm\ :math:`^3`.
* ``vp_hist.txt``: mass-weighted mean particle velocity in the *x* direction in km/s.

Examples
--------

Use 20 Å bins and sample every 1000 steps::

  dump_shock_nemd interval 1000 bin_size 20

Notes
-----

None.
