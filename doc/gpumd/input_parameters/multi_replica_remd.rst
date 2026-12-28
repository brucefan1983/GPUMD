.. _kw_multi_replica_remd:
.. _replica_remd:
.. index::
   single: multi_replica remd (keyword in run.in)

``multi_replica`` (REMD)
============================

Exchange temperatures at fixed volume [Sugita1999]_ or temperatures and pressures in NPT [Okabe2001]_.

Syntax
------

NVT exchange::

  ensemble nvt_bdp <T_min> <T_max> <T_coup>
  multi_replica remd replicas <number> [<per_gpu>] exchange <interval> temp <T_min> <T_max> [options]

.. _replica_remd_npt:

For NPT, use isotropic :ref:`npt_scr <kw_ensemble_standard>` and specify the number of temperatures ``M_T``::

  ensemble npt_scr <T_min> <T_max> <T_coup> <p_hydro> <C_hydro> <p_coup>
  multi_replica remd replicas <number> [<per_gpu>] exchange <interval> temp <T_min> <T_max> <M_T> [options]

Write all ``multi_replica`` options on one line.

Parameters
----------

* ``number`` must be at least 2.
  See :ref:`kw_multi_replica` for GPU allocation and other supported commands.
* ``exchange <interval>`` sets the positive number of MD steps between exchange rounds.
* ``temp`` sets the positive, strictly increasing temperatures in K.
  NVT uses one temperature per replica.
  Use ``spacing geometric`` (default) or ``spacing linear`` for a range, or replace the range and its count with ``temp <filename>`` using a :ref:`temperature file <replica_temperatures>`.
* Match the ``ensemble`` temperatures to the ladder endpoints and set ``T_coup`` to at least one MD step.
* ``equilibrate <steps>`` adds independent equilibration steps before production (default 0).
* ``resume <prefix>`` continues from :ref:`restart files <replica_restart>`, normally with ``resume remd``.
  Omit equilibration when resuming.

NPT settings
^^^^^^^^^^^^

Use a fully periodic, axis-aligned orthogonal box with at least two atoms and a :ref:`compatible potential <replica_kw_potential>`.
Each replica evolves its own box with BDP [Bussi2007b]_ and isotropic SCR [Bernetti2020]_.

* ``pressure <P_min> <P_max> <M_P>`` generates a linear pressure ladder in GPa.
  Alternatively, ``pressure <filename>`` reads strictly increasing pressures separated by whitespace, with ``#`` starting a comment.
  Negative pressures are allowed.
* For temperature-dependent pressure ladders, replace ``pressure`` with ``pressure_grid <filename>``.
  Give one row per temperature with ``M_P`` strictly increasing pressures per row.
  If rows differ, an exchange along the temperature axis can also change the pressure.
* Use ``number = M_T * M_P``.
  A range with a single value requires equal endpoints.
  Without a pressure option, all replicas use ``p_hydro`` and ``M_P`` is 1.
* Set ``p_hydro`` to the lowest pressure in the grid and ``C_hydro`` to the estimated bulk modulus in GPa, with :math:`0<C_{\rm hydro}\le 2000`.
* ``pcouple_interval <steps>`` sets the positive interval between barostat updates (default 10 steps).
  Set ``p_coup`` to at least twice this interval.
  Check stability and sampling accuracy when increasing the interval.
  A length change above 5% in one update stops the run.

Output
------

Use the :ref:`NVT diagnostics <replica_output_files>` or :ref:`NPT diagnostics <replica_remd_npt_output>` to track assignments and acceptance rates.
Collect equilibrium samples by condition label, since a replica can visit different conditions.

Examples
--------

For NVT see the :ref:`complete input <replica_run_in>`.
For six temperatures and four pressures in NPT::

  potential nep.txt
  time_step 0.5
  ensemble npt_scr 250 300 100 0 2.0 1000
  multi_replica remd replicas 24 exchange 200 temp 250 300 6 pressure 0 0.15 4 equilibrate 20000
  dump_xyz -1 0 2000 trajectory.xyz velocity
  run 200000

For pressure exchange alone, try ``temp 300 300 1 pressure 0 1 8`` with eight replicas and ``ensemble npt_scr 300 300 100 0 50 1000``.

Notes
-----

Exchange rounds cycle through neighboring pairs starting at even temperature indices, even pressure indices, odd temperature indices and odd pressure indices.
A dimension of size one is skipped and a dimension of size two always uses its sole pair.

Accepted exchanges swap conditions while positions and boxes stay with their replicas.
Velocities scale by :math:`\sqrt{T_{\rm new}/T_{\rm old}}`.
For replicas :math:`i,j` at conditions :math:`a,b` the NPT log acceptance ratio is

.. math::

   (\beta_a-\beta_b)(E_i-E_j)
   +(\beta_a P_a-\beta_b P_b)(V_i-V_j).

Use :math:`\beta=1/(k_{\rm B}T)`, total potential energies in eV, pressures in eV/Å³ and volumes in Å³.
For NVT, only the energy term applies.
