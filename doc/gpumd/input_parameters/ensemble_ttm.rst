.. _kw_ensemble_ttm:

``ensemble`` (TTM)
======================

Couple a group of atoms to an electron temperature grid using the two-temperature model (TTM).
``heat_ttm`` adds two local heat baths.

Syntax
------

::

  ensemble ttm <grid_parameters> [options]
  ensemble heat_ttm <T> <T_coup> <delta_T> <source> <sink> <grid_parameters> [options]

Replace ``grid_parameters`` on the same line with::

  <grouping_method> <group_id> <Ce> <rho_e> <kappa_e> <gamma_p> <gamma_s> <v_0> <nx> <ny> <nz> <T_e_init>

Parameters
----------

Both ensembles require a fully periodic, axis-aligned orthogonal box.
For ``heat_ttm``, specify the first five parameters as for :ref:`heat_lan <kw_ensemble_heat>` with group labels in grouping method 0.
The source and sink must be disjoint from the group coupled to the grid.

* ``grouping_method`` and ``group_id`` select a group to couple to the grid.
* ``Ce`` and ``rho_e`` are the positive heat capacity per electron (eV/K) and electron number density (Å\ :sup:`-3`).
* ``kappa_e`` is the nonnegative electron thermal conductivity in eV/(ps K Å).
* ``gamma_p`` and ``gamma_s`` are the electron-phonon and stopping friction coefficients in amu/ps.
  Use positive ``gamma_p`` and nonnegative ``gamma_s`` and threshold speed ``v_0`` (Å/ps).
* ``nx``, ``ny`` and ``nz`` are positive grid dimensions. ``T_e_init`` is the positive initial electron temperature in K.

Options
^^^^^^^

* ``ttm_out_interval <steps>`` sets the positive snapshot interval (default 1).
* ``ttm_infile <file>`` supplies initial temperatures as ``ix iy iz T_e`` in K.
  Set ``T_e`` to a positive value in cells that exchange energy and to zero in inactive cells.
* ``ttm_properties_file <file>`` supplies ``ix iy iz C_vol kappa_e gamma_p eta``.
  These override the uniform heat capacity ``Ce * rho_e`` in eV/(K Å³), conductivity and electron-phonon friction.
  Use positive ``C_vol`` in cells that exchange energy, nonnegative ``kappa_e`` and ``gamma_p``, and ``eta`` between 0 and 1 inclusive.
  Both input files require one row per cell with 1-based indices.
* ``ttm_source <source>`` adds heat in eV/(ps Å³), multiplied by the dimensionless absorption efficiency ``eta`` if supplied.
* ``ttm_active_x``, ``ttm_active_y`` and ``ttm_active_z`` each take ``all``, a 1-based cell index or an inclusive range such as ``3:10`` or ``3-10``.
  Inactive cells stay at zero temperature and exchange no energy.

.. _ttm_electron_temperature_out:

Output
------

.. index::
   single: ttm_electron_temperature.out (output file)

Each run overwrites ``ttm_electron_temperature.out`` with a ``#`` header and snapshots at step 0 and every ``ttm_out_interval`` steps thereafter.
Each snapshot begins with ``# step <step>`` followed by one row per grid cell, ``ix iy iz T_e``.
Indices start at 1, with ``ix`` varying fastest, then ``iy`` and ``iz``.
The electron temperature ``T_e`` is in K and is zero in inactive cells.

Examples
--------

Read an initial temperature profile and save snapshots every 50 steps::

  ensemble ttm 0 0 1.0 1.0 0.005 0.01 0.0 100.0 1 1 12 300 ttm_infile te_init.dat ttm_out_interval 50

Add heat baths in groups 0 and 1 of grouping method 0, with the grid coupled to group 0 of method 1::

  ensemble heat_ttm 300 100 30 0 1 1 0 1.0 1.0 0.005 0.02 0.0 100.0 1 1 40 300 ttm_out_interval 100

Notes
-----

The uniform electron grid spans the full MD box.
