.. _kw_mc:
.. index::
   single: mc (keyword in run.in)

``mc``
==========

Combine Monte Carlo (:term:`MC`) trials with :term:`MD`.
Use a single short-range energy NEP (``model nep``, optionally with ZBL) in :ref:`nep.txt format <nep_txt>` for both MD and trial energies.

Syntax
------

::

  mc canonical <md_steps> <trials> <T_i> <T_f> [group <method> <id>]
  mc sgc <md_steps> <trials> <T_i> <T_f> <n> <species> <mu> ... [group <method> <id>]
  mc vcsgc <md_steps> <trials> <T_i> <T_f> <n> <species> <phi> ... <kappa> [group <method> <id>]
  mc gcmc <md_steps> <sweeps> <T_i> <T_f> <a_plus> <n_sep> <n> <species> <mu> <mass> <e0> ... [options]

Parameters
----------

Every ``md_steps`` MD steps, perform ``trials`` MC trials or ``sweeps`` grand canonical sweeps.
Use positive integer counts. The MC temperature ramps linearly between positive ``T_i`` and ``T_f`` in K.
Use distinct species supported by the NEP model.

For the first three modes, ``group`` restricts trials to a group. By default the sampling region is the entire system.

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - Mode
     - Trial
     - Initial sampling region
   * - ``canonical``
     - Exchange species at fixed composition
     - At least two species present. Use either all fixed or all mobile atoms.
   * - ``sgc``
     - Transmute one atom
     - At least one of the 2–4 listed species present.
   * - ``vcsgc``
     - Transmute with concentration bias
     - Same as ``sgc``.
   * - ``gcmc``
     - Insert or delete an atom
     - Fully periodic box. See the separate group rules below.

Semi-grand canonical sampling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :term:`SGC` and :term:`VCSGC`, set ``n`` to the number of species and supply one symbol-value pair per species.
Only differences between the supplied values matter.

**SGC.** Enter chemical potentials ``mu`` in eV.
For a change from species :math:`a` to :math:`b` with potential energy change :math:`\Delta U`, the acceptance probability is

.. math::

   P_{a\to b}=\min\left[1,\exp\left(-\frac{\Delta U+\mu_b-\mu_a}{k_{\rm B}T}\right)\right].

Increasing :math:`\mu_b` disfavors conversion into :math:`b`.
For the convention :math:`U-\sum_s\mu_s^{\rm phys}N_s`, use :math:`\mu_s=-\mu_s^{\rm phys}` up to a common additive constant.

**VCSGC.** Use dimensionless ``phi`` values to control mean concentrations and a nonnegative dimensionless ``kappa``.
Positive ``kappa`` constrains concentration fluctuations.
Start with ``kappa`` near 100 and increase it if fluctuations are excessive.
For a binary scan, setting :math:`\phi_A=-\phi` and :math:`\phi_B=\phi` with :math:`\phi` from -1.2 to 1.2 sweeps the difference from -2.4 to 2.4.
Check the sampled concentrations. The normalization differs from [Sadigh2012a]_ and [Sadigh2012b]_ (see [Rahm2021]_).

Grand canonical sampling
^^^^^^^^^^^^^^^^^^^^^^^^

Each sweep selects cells separated by at least ``n_sep`` radial cutoffs [MoeiniArdakani2021]_.
Each selected cell makes one trial for a randomly chosen species.
With probability ``a_plus`` (strictly between 0 and 1), try inserting an atom at a random position in the cell.
Otherwise try deleting a random atom of that species in the cell.

Set ``n`` to the positive number of species. For each, enter the following four values.

* ``species`` — chemical symbol.
* ``mu`` — chemical potential in eV relative to the isolated atom. Increasing it favors insertion.
* ``mass`` — positive mass in Da for the thermal de Broglie wavelength and inserted atoms.
* ``e0`` — isolated-atom NEP energy in eV, or ``auto`` to calculate it.

The following options can follow the species list.

* ``parallel`` evaluates trials in parallel on the GPU. Use a positive integer ``n_sep``, at least 2 with ``parallel``.
* ``seed <value>`` sets a nonnegative integer random seed.
* ``group <method> <id>`` assigns inserted atoms to this group and restricts deletions to its members.
  All other grouping methods assign inserted atoms to group 0.
  Without ``group``, any listed species can be deleted and inserted atoms join group 0 in every grouping method. Check any ``fix`` or ``move`` applied to group 0.
* ``overlap_cutoff <count> <species> <d> ...`` supplies ``count`` species-distance pairs.
  Reject an insertion or deletion if the atom is closer than ``d`` Å to another atom. Use distances from zero to the NEP radial cutoff.

GCMC files and timing
^^^^^^^^^^^^^^^^^^^^^

Place one ``mc gcmc`` line anywhere in :ref:`run.in <run_in>`.
Use exactly one ``run`` with a step count divisible by ``md_steps``.
Each block of ``md_steps`` is a separate MD run followed by MC trials. At least two atoms must remain.

* GPUMD saves the original :ref:`model.xyz <model_xyz>` as ``model.xyz.original`` and updates ``model.xyz`` after each block.
  Start in a directory free of ``model.xyz.original`` and the reserved ``gcmc_subrun.xyz``. Leave ``gcmc_subrun.xyz`` out of ``run.in``.
* Put ``replicate``, ``velocity``, ``change_box``, ``minimize``, ``velocity_ramp`` and static calculations before ``run``. They execute only in the first block.
* :ref:`Standard <kw_ensemble_standard>`, :ref:`QTB <kw_ensemble_qtb>` and :ref:`MTTK <kw_ensemble_mttk>` target ramps span the full run.
  Each block resets the step counter, thermostat, barostat and averaging windows.
* Intervals for ``dump_thermo``, ``dump_xyz``, ``dump_restart``, ``dump_dipole``, ``dump_polarizability`` and ``active`` must divide ``md_steps`` or be multiples of it.
  Use a ``dump_xyz`` filename without a trailing ``*``.
  Both ``dump_observer`` intervals and the product of the ``compute`` sampling and output intervals must divide ``md_steps``.

Output
------

See :ref:`mcmd.out <mcmd_out>` for acceptance ratios, concentrations and trial counts.

Examples
--------

Attempt 200 exchanges every 100 MD steps in group 3 of grouping method 1 while cooling from 500 to 100 K::

  mc canonical 100 200 500 100 group 1 3

Favor Au-to-Cu changes through the SGC chemical potential difference::

  mc sgc 100 1000 300 300 2 Cu 0 Au 0.6

Constrain Al and Ag concentration fluctuations at 500 K::

  mc vcsgc 200 1000 500 500 2 Al -2 Ag 0 10000

Attempt H insertion and deletion with equal probability and a 1 Å overlap cutoff::

  mc gcmc 100 1 300 300 0.5 3 1 H -2.5 1.008 auto parallel overlap_cutoff 1 H 1.0

Notes
-----

All modes require a single potential. In native GPUMD, omit ``dftd3`` and ``potential_mode`` from ``run.in``.
Use separate runs for path-integral ensembles and ``add_indenter``.

* For ``canonical``, ``sgc`` and ``vcsgc``, also separate thermodynamic integration, ``dump_dipole``, ``dump_polarizability``, ``compute_extrapolation``, ``add_spring``, ``plumed``, ``compute_dos``, ``compute_msd``, ``compute_sdc``, ``compute_ic``, ``compute_hac``, ``compute_viscosity``, ``compute_shc``, ``compute_hnemd``, ``compute_hnemdec``, ``compute_gkma``, ``compute_hnema`` and ``compute_lsqt`` from MC.
* For ``sgc`` and ``vcsgc``, also separate :ref:`compute_rdf <kw_compute_rdf>`, :ref:`compute_angular_rdf <kw_compute_angular_rdf>` and :ref:`MSST <kw_ensemble_msst>` from MC.
* Keep other ``mc`` commands, :ref:`deposit <kw_deposit>`, :ref:`dump_netcdf <kw_dump_netcdf>`, ``add_indenter``, :ref:`ti_nep <kw_ensemble_ti_nep>` and Spin models out of a GCMC input.
