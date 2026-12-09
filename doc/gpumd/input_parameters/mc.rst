.. _kw_mc:
.. index::
   single: mc (keyword in run.in)

``mc``
==========

The ``mc`` keyword is used to carry out Monte Carlo (:term:`MC`) trial steps, usually in combination with a :term:`MD` simulation.
Four :term:`MC` ensembles are supported, including the canonical, the semi-grand canonical (:term:`SGC`), the variance-constrained semi-grand canonical (:term:`VCSGC`) [Sadigh2012a]_ [Sadigh2012b]_, and the grand canonical [MoeiniArdakani2021]_ ensemble.

This keyword requires a short-range energy NEP (``model nep``), with optional ZBL correction, in the :ref:`nep.txt format <nep_txt>`.

Syntax
------

::

    mc canonical <md_steps> <mc_trials> <T_i> <T_f> [group <grouping_method> <group_id>]
    mc sgc <md_steps> <mc_trials> <T_i> <T_f> <num_species> {<species_0> <mu_0> <species_1> <mu_1> ...} [group <grouping_method>  <group_id>]
    mc vcsgc <md_steps> <mc_trials> <T_i> <T_f> <num_species> {<species_0> <phi_0> <species_1> <phi_1> ...} <kappa> [group <grouping_method>  <group_id>]
    mc gcmc <md_steps> <num_sweeps> <T_i> <T_f> <a_plus> <n_sep> <num_species> {<species_0> <mu_0> <mass_0> <e0_0> ...} [parallel] [seed <seed>] [overlap_cutoff <num> {<species> <d>} ...] [group <grouping_method> <group_id>]

Parameters
----------

For the ``canonical``, ``sgc``, and ``vcsgc`` forms, ``mc_trials`` trials are performed every ``md_steps`` MD steps.
The parameters of the ``gcmc`` form are described in its own section below.
The MC target temperature changes linearly from ``T_i`` to ``T_f`` during the run.

* The listed species must be distinct and supported by the :term:`NEP` model.

* For the ``canonical``, ``sgc``, and ``vcsgc`` ensembles, there is an option to specify the grouping method ``grouping_method`` and the group ID ``group_id`` in the given grouping method, after the parameter ``group``.
  The functionality is illustrated in the example section below.

* For the ``canonical``, ``sgc``, and ``vcsgc`` ensembles, there must be at least one listed species in the initial model system or specified group. For example, if you list Au and Cu for doing :term:`SGC` :term:`MC`, the system or the specified group must have some Au or Cu atoms (or both); otherwise the :term:`MC` trial cannot get started.

``canonical``
^^^^^^^^^^^^^^^^^
Canonical sampling exchanges atomic species while keeping their counts fixed.

``sgc``
^^^^^^^^^^^
SGC sampling uses species transmutations with chemical-potential differences.

``num_species`` specifies the number of species that are to be included in the sampling.
It must be no less than 2 and no larger than 4.
After specifying the number of species, one needs to specify their chemical symbols (``species_i``) and chemical potentials (``mu_i``) in units of eV.
The species can be listed in arbitrary order.
Note that only the differences between the chemical potentials matter.

For a trial transmutation from species :math:`a` to species :math:`b`, GPUMD uses the acceptance probability

.. math::

   P_{a\to b}=\min\left[1,\exp\left(-\frac{\Delta U+\mu_b-\mu_a}{k_{\rm B}T}\right)\right],

where :math:`\Delta U` is the change in potential energy.
Thus, increasing the input :math:`\mu_b` makes conversion into species :math:`b` less favorable.
For a convention based on :math:`U-\sum_s\mu_s^{\rm phys}N_s`, the corresponding input values are :math:`\mu_s=-\mu_s^{\rm phys}` up to a common additive constant.

``vcsgc``
^^^^^^^^^^^^^
VCSGC sampling adds a concentration bias.

``num_species`` specifies the number of species that are to be included in the sampling.
It must be no less than 2 and no larger than 4.
After specifying the number of species, one needs to specify their chemical symbols (``species_i``) and dimensionless concentration-bias parameters (``phi_i`` = :math:`\phi_i`).
The species can be listed in arbitrary order.
Only differences between the :math:`\phi_i` parameters enter the acceptance criterion.
Next one needs to specify the (dimensionless) ``kappa`` parameter (:math:`\kappa`).

The :math:`\phi` and :math:`\kappa` parameters constrain the average and variance of the species concentrations, respectively.
For a binary system, a symmetric scan can use :math:`\phi_A=-\phi` and :math:`\phi_B=\phi`, varying the common scan parameter :math:`\phi` approximately from -1.2 to +1.2.
This changes :math:`\phi_B-\phi_A` from -2.4 to +2.4; it is distinct from varying only one species parameter while fixing the other.
The resulting compositions depend on the interactions and temperature and should be checked from the sampled concentrations.
Typically a :math:`\kappa` value of 100 is suitable.
If the concentration fluctuations are too large (e.g., deep with miscibility gaps) one should increase this value.

The parameter normalization differs from that used in the original papers [Sadigh2012a]_ [Sadigh2012b]_; see also [Rahm2021]_.

``gcmc``
^^^^^^^^^^^^
Grand canonical sampling inserts and deletes atoms of the listed species.

Every ``md_steps`` :term:`MD` steps, ``num_sweeps`` sweeps of insertion and deletion trials are performed, while the temperature changes linearly from ``T_i`` to ``T_f``.
The box is divided into cells of width about the radial cutoff of the :term:`NEP` model.
In each sweep, a random set of cells at least ``n_sep`` cutoffs apart is chosen [MoeiniArdakani2021]_, and each of them makes one trial: a species is chosen at random, and an insertion at a random point of the cell is tried with probability ``a_plus`` (0 < ``a_plus`` < 1), otherwise the deletion of a random atom of that species in the cell.
The energy change is calculated with the :term:`NEP` model only.
Its neighbor lists use the cutoff of each pair of species and the maximum numbers of neighbors of the :term:`NEP` model with a margin of 25%, as in the :term:`MD`. The atoms within the largest radial cutoff of a trial are collected first, with room for the maximum number of radial neighbors times the cube of the ratio of the largest to the smallest radial cutoff. The run stops with an error if a list exceeds its capacity.

* ``num_species``: number of species to be inserted and deleted.
  For each species, one specifies the chemical symbol (``species_i``), the chemical potential (``mu_i``) in eV relative to the isolated atom, the mass (``mass_i``) in Dalton used for the thermal de Broglie wavelength and for the inserted atoms, and the energy of an isolated atom given by the :term:`NEP` model (``e0_i``) in eV, or ``auto`` to calculate it.
* ``parallel``: evaluate the trials of a sweep in parallel on the GPU.
  ``n_sep`` must then be at least 2, because the energy change of a trial depends on the atoms within two cutoffs of it.
* ``seed``: seed of the random numbers.
* ``group``: inserted atoms join group ``group_id`` of grouping method ``grouping_method`` and group 0 of the other grouping methods, and only the atoms of this group are deleted, which keeps the insertions and deletions reversible. Without this option, any atom of a listed species can be deleted.
* ``overlap_cutoff``: an insertion of species ``species`` closer than ``d`` (in Å) to another atom is rejected before the energy is calculated, and so is the deletion of an atom of that species that has another atom closer than ``d``, which keeps the insertions and deletions reversible. ``d`` must not exceed the radial cutoff of the :term:`NEP` model.

When ``mc gcmc`` is used, the :ref:`run <kw_run>` is split into sub-runs of ``md_steps`` steps, similar to the :ref:`deposit keyword <kw_deposit>`.
Each sub-run is an ordinary :term:`MD` run of the input with the ``mc gcmc`` line removed.
After each sub-run, the final structure (positions, masses, velocities, and group labels) is read back, the trials are performed, and the result is written to :ref:`model.xyz <model_xyz>` for the next sub-run.
:ref:`run.in <run_in>` is not changed.
The final structure of each sub-run is passed to the trials through the file ``gcmc_subrun.xyz``, which is reserved for this purpose and cannot be used in :ref:`run.in <run_in>`.
The original ``model.xyz`` is kept as ``model.xyz.original``, and ``model.xyz`` holds the structure after the last trials when the run finishes.
The run stops with an error if ``model.xyz.original`` or ``gcmc_subrun.xyz`` already exists, so that existing files are not overwritten.

* The ``mc gcmc`` line can appear anywhere in :ref:`run.in <run_in>`, and any ensemble except the path-integral ensembles can be used for the :term:`MD` part.
* :ref:`run.in <run_in>` must contain exactly one ``run`` keyword, and its number of steps must be a multiple of ``md_steps``.
* The commands that act when they are read, i.e., :ref:`replicate <kw_replicate>`, :ref:`change_box <kw_change_box>`, :ref:`minimize <kw_minimize>`, :ref:`compute_phonon <kw_compute_phonon>`, :ref:`compute_hessian <kw_compute_hessian>`, :ref:`compute_cohesive <kw_compute_cohesive>`, :ref:`compute_elastic <kw_compute_elastic>`, and :ref:`velocity_ramp <kw_velocity_ramp>`, are executed only in the first sub-run and must appear before ``run``.
* If the target temperature or pressure of the :ref:`standard <kw_ensemble_standard>`, :ref:`QTB <kw_ensemble_qtb>`, or :ref:`MTTK <kw_ensemble_mttk>` ensemble changes during the run (``T_1`` to ``T_2``, or ``p_1`` to ``p_2``), the targets of each sub-run are set so that they change linearly over the whole run.
* ``mc gcmc`` cannot be combined with other ``mc`` lines, with :ref:`deposit <kw_deposit>`, with :ref:`add_indenter <kw_add_indenter>`, with :ref:`dump_netcdf <kw_dump_netcdf>`, with the :ref:`path-integral ensembles <kw_ensemble_pimd>` (``pimd``, ``pimd_scr``, ``rpmd``, and ``trpmd``), with the ``average`` mode of :ref:`dump_observer <kw_dump_observer>`, or with spin models.
* The box must be periodic in all directions.
* The trials use the first :ref:`potential <kw_potential>` in :ref:`run.in <run_in>`, which is also the potential that propagates the :term:`MD`.
* Without ``group``, inserted atoms belong to group 0 of every grouping method, so keywords that act on group 0, such as :ref:`fix <kw_fix>` and :ref:`move <kw_move>`, also act on them.
* The run stops with an error if the trials leave fewer than two atoms.
* Each sub-run starts from step 0 and appends to the output files. The state of the thermostat and barostat and the averaging windows of the outputs restart in every sub-run.
* The interval of :ref:`dump_thermo <kw_dump_thermo>`, :ref:`dump_xyz <kw_dump_xyz>`, :ref:`dump_restart <kw_dump_restart>`, :ref:`dump_dipole <kw_dump_dipole>`, :ref:`dump_polarizability <kw_dump_polarizability>`, ``dump_cg``, and :ref:`active <kw_active>` must divide ``md_steps`` or be a multiple of it, and the outputs are then written at the same steps as in a run without ``mc gcmc``.
  The intervals of :ref:`dump_observer <kw_dump_observer>`, and the product of the sample and output intervals of :ref:`compute <kw_compute>`, must divide ``md_steps``.
  A ``dump_xyz`` filename ending in ``*`` cannot be used.

Output
------

Monte Carlo statistics are written to :ref:`mcmd.out <mcmd_out>`.

Examples
--------

Example 1
^^^^^^^^^

An example for sampling in the canonical ensemble is::

  mc canonical 100 200 500 100 group 1 3

This means

* Perform 200 :term:`MC` trials after every 100 :term:`MD` steps.
* Change the temperature for the :term:`MC` simulation linearly from 500 to 100 K.
* Only the atoms in group 3 of grouping method 1 will be considered during :term:`MC` sampling.

Example 2
^^^^^^^^^

Here is an example for :term:`MC` sampling the :term:`SGC` ensemble::

  mc sgc 100 1000 300 300 2 Cu 0 Au 0.6

This means

* Perform 1000 :term:`MC` trials after every 100 :term:`MD` steps.
* The temperature for the :term:`MC` ensemble will be kept at 300 K.
* Only the Cu and Au atoms are involved in the :term:`MC` process.
  The input parameter for Au is 0.6 eV higher than that for Cu, so the parameter contribution to the acceptance exponent favors Au-to-Cu transmutations.

Example 3
^^^^^^^^^

Here is an example for sampling in the :term:`VCSGC` ensemble::

  mc vcsgc 200 1000 500 500 2 Al -2 Ag 0 10000

This means

* Perform 1000 :term:`MC` trials after every 200 :term:`MD` steps.
* The temperature for the :term:`MC` ensemble will be kept at 500 K.
* Only the Al and Ag atoms are involved in the :term:`MC` process.
  The dimensionless :math:`\phi` parameters for Al and Ag are -2 and 0, respectively.
  The dimensionless :math:`\kappa` parameter is 10000.

Example 4
^^^^^^^^^

Here is an example for inserting and deleting H atoms in the grand canonical ensemble::

  mc gcmc 100 1 300 300 0.5 3 1 H -2.5 1.008 auto parallel overlap_cutoff 1 H 1.0
  potential nep.txt

This means

* Perform one sweep of insertion and deletion trials of H after every 100 :term:`MD` steps at 300 K.
* Insertions and deletions are proposed with equal probabilities, in cells at least 3 cutoffs apart.
* The chemical potential of H is -2.5 eV, and the energy of an isolated H atom is calculated from the :term:`NEP` model.
* Insertions closer than 1 Å to another atom, and deletions of H atoms that have another atom within 1 Å, are rejected.

Notes
-----

MC evaluates trial energy changes using only the first NEP potential.
In native GPUMD, MC is incompatible with ``dftd3`` anywhere in ``run.in``.

Within the same :ref:`run <kw_run>`:

* SGC and VCSGC are incompatible with :ref:`compute_rdf <kw_compute_rdf>`, :ref:`compute_angular_rdf <kw_compute_angular_rdf>`, and :ref:`MSST <kw_ensemble_msst>`.
* MC is incompatible with path-integral and thermodynamic integration ensembles.
* MC is incompatible with ``dump_dipole``, ``dump_polarizability``, ``compute_extrapolation``, ``add_spring``, ``plumed``, ``compute_dos``, ``compute_msd``, ``compute_sdc``, ``compute_ic``, ``compute_hac``, ``compute_viscosity``, ``compute_shc``, ``compute_hnemd``, ``compute_hnemdec``, ``compute_gkma``, ``compute_hnema``, and ``compute_lsqt``.
* :ref:`dump_observer <kw_dump_observer>` in ``average`` or ``sum`` mode is incompatible with MC when multiple potentials are supplied.
