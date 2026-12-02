.. _reaxff:
.. index::
   single: ReaxFF potential
   single: Reactive force field

ReaxFF potential
================

:program:`GPUMD` implements the reactive force field (ReaxFF) with dynamic charge equilibration (QEq), following the functional forms of van Duin *et al.* (Chenoweth *et al.*, 2008; Aktulga *et al.*, 2012).
It reads standard ``ffield.reax`` parameter files directly, supports up to 32 atom types, provides runtime selection between single (FP32) and double (FP64) precision, and accelerates nonbonded and QEq evaluations with 1D cubic Hermite lookup tables.

Potential form
--------------

In ReaxFF, covalent connectivity is represented continuously through distance-dependent bond orders rather than fixed topology, allowing chemical bonds to form and break smoothly during :term:`MD` simulations.
The total potential energy is decomposed into bonded, nonbonded, and charge-equilibration contributions:

.. math::

   E_{\mathrm{system}}
   = E_{\mathrm{bond}}
   + E_{\mathrm{lp}}
   + E_{\mathrm{over}}
   + E_{\mathrm{under}}
   + E_{\mathrm{val}}
   + E_{\mathrm{pen}}
   + E_{\mathrm{coa}}
   + E_{\mathrm{tors}}
   + E_{\mathrm{conj}}
   + E_{\mathrm{H\text{-}bond}}
   + E_{\mathrm{vdW}}
   + E_{\mathrm{Coul}}
   + E_{\mathrm{QEq}}.

Bond orders
^^^^^^^^^^^

For each pair :math:`(i, j)` within ``bond_cut``, uncorrected :math:`\sigma`, :math:`\pi`, and :math:`\pi\pi` bond orders are computed from the interatomic distance :math:`r_{ij}`:

.. math::

   \mathrm{BO}'_{ij}
   = \mathrm{BO}'^{\sigma}_{ij} + \mathrm{BO}'^{\pi}_{ij} + \mathrm{BO}'^{\pi\pi}_{ij}
   = \exp\!\left[p_{\mathrm{bo}1}\!\left(\frac{r_{ij}}{r_0^{\sigma}}\right)^{p_{\mathrm{bo}2}}\right]
   + \exp\!\left[p_{\mathrm{bo}3}\!\left(\frac{r_{ij}}{r_0^{\pi}}\right)^{p_{\mathrm{bo}4}}\right]
   + \exp\!\left[p_{\mathrm{bo}5}\!\left(\frac{r_{ij}}{r_0^{\pi\pi}}\right)^{p_{\mathrm{bo}6}}\right].

Pairs with :math:`\mathrm{BO}'_{ij}` above the force-field cutoff (``0.01 * gp[29]``) are retained and corrected for local over-coordination and 1--3 bond-order effects to obtain the corrected bond orders :math:`\mathrm{BO}_{ij}`, :math:`\mathrm{BO}^{\sigma}_{ij}`, :math:`\mathrm{BO}^{\pi}_{ij}`, and :math:`\mathrm{BO}^{\pi\pi}_{ij}`.

Bonded interactions
^^^^^^^^^^^^^^^^^^^

* **Bond energy** (:math:`E_{\mathrm{bond}}`): attractive covalent energy as a function of :math:`\mathrm{BO}^{\sigma}_{ij}`, :math:`\mathrm{BO}^{\pi}_{ij}`, and :math:`\mathrm{BO}^{\pi\pi}_{ij}`, including terminal triple-bond stabilization.
* **Lone-pair, over- and under-coordination** (:math:`E_{\mathrm{lp}}, E_{\mathrm{over}}, E_{\mathrm{under}}`): penalize deviations of the total bond order from the optimal atomic valency, account for lone-pair electrons, and apply the :math:`\mathrm{C}_2` destabilization correction.
* **Three-body valence angles** (:math:`E_{\mathrm{val}}, E_{\mathrm{pen}}, E_{\mathrm{coa}}`): bond-order-weighted valence angle energy, double-bond penalty, and three-body conjugation terms for triplets exceeding ``thb_cut`` and ``thb_cutsq``.
* **Four-body torsions** (:math:`E_{\mathrm{tors}}, E_{\mathrm{conj}}`): dihedral angle and four-body conjugation energies (automatically skipped when the active elements have no torsion parameters).
* **Hydrogen bonds** (:math:`E_{\mathrm{H\text{-}bond}}`): donor--hydrogen--acceptor interaction for :math:`\mathrm{X{-}H\cdots Y}` triplets within ``hbond_cut`` (automatically skipped when no hydrogen-bond parameters are active).

Nonbonded interactions and QEq
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Nonbonded van der Waals (:math:`E_{\mathrm{vdW}}`, shielded Morse form with optional inner-wall and low-gradient London dispersion correction ``lgvdw``) and shielded Coulomb (:math:`E_{\mathrm{Coul}}`) interactions are evaluated for all atom pairs within ``nonb_cut`` and smoothly truncated to zero between ``nonb_low`` and ``nonb_cut`` using a seventh-order taper polynomial :math:`\mathrm{Tap}(r)`.

At every force evaluation (when ``qeq 1``), atomic partial charges :math:`q_i` are determined by minimizing the electrostatic energy subject to total charge neutrality :math:`\sum_i q_i = 0`:

.. math::

   E_{\mathrm{QEq}} + E_{\mathrm{Coul}}
   = \sum_i \left(\chi_i q_i + \frac{1}{2}\eta_i q_i^2\right)
   + \frac{1}{2} \sum_{i \neq j} \mathrm{Tap}(r_{ij})
     \frac{C_{\mathrm{ele}}\, q_i q_j}{\left(r_{ij}^3 + \gamma_{ij}^{-3}\right)^{1/3}}.

:program:`GPUMD` solves the resulting coupled linear systems using a dual Jacobi-preconditioned conjugate-gradient (CG) solver with fourth-order charge history extrapolation.

File format
-----------

A ReaxFF potential is loaded via a wrapper file (for example, ``reaxff.txt``) passed to the :ref:`potential <kw_potential>` command in ``run.in``.
The first line declares ``reaxff``, the number of atom types, and the chemical symbols (which may be listed in any order, provided each symbol exists in the ``ffield`` parameter file; :program:`GPUMD` maps them automatically to :ref:`model.xyz <model_xyz>`).
Subsequent lines specify key--value pairs; text following ``#`` is treated as a comment.

Minimal example (all optional parameters use defaults)::

   reaxff 3 C H O
   ffield ffield.reax.CHO_2008

Full configuration showing all supported keywords and their default values::

   reaxff 3 C H O
   ffield ffield.reax.CHO_2008
   precision single
   qeq 1
   qeq_tol 1e-6
   qeq_maxiter 200
   qeq_freq 1
   qeq_check_freq 4
   lgvdw 0
   bond_cut 5.0
   hbond_cut 7.5
   thb_cut 0.001
   thb_cutsq 1e-5
   tabulate 4096
   # nonb_low 0.0
   # nonb_cut 10.0
   max_nbrs 600
   max_bonds 32
   max_hbonds 128

.. list-table:: Keywords supported in the ReaxFF wrapper file.
   :header-rows: 1
   :widths: 18 16 66

   * - Keyword
     - Default
     - Description
   * - ``ffield``
     - *required*
     - Path to a standard van Duin ``ffield.reax`` parameter file. Relative paths are searched in the working directory first, then relative to the wrapper file directory.
   * - ``precision``
     - ``single``
     - Floating-point precision for force and QEq evaluation: ``single`` (``float`` / ``fp32``) or ``double`` (``fp64``).
   * - ``qeq``
     - ``1``
     - Enable (``1``) or disable (``0``) dynamic QEq charge equilibration. When ``0``, fixed charges are initialized from ``model.xyz`` (or ``0`` if no ``charge`` column is present).
   * - ``qeq_tol``
     - ``1e-6``
     - Relative residual tolerance for the QEq CG solver.
   * - ``qeq_maxiter``
     - ``200``
     - Maximum CG iterations per QEq solve.
   * - ``qeq_freq``
     - ``1``
     - Interval between QEq solves. Currently only ``1`` (every force evaluation) is supported so that segmented ``run`` blocks produce identical trajectories.
   * - ``qeq_check_freq``
     - ``4``
     - Number of CG iterations between host convergence checks (reduces device-to-host synchronization overhead).
   * - ``lgvdw``
     - ``0``
     - Enable (``1``) or disable (``0``) low-gradient long-range dispersion correction (requires a matching ``lg`` force-field file).
   * - ``bond_cut``
     - ``5.0``
     - Neighbor cutoff in Å for bond-order construction.
   * - ``hbond_cut``
     - ``7.5``
     - Cutoff in Å for hydrogen-bond interactions (``0.0`` disables hydrogen bonds).
   * - ``thb_cut``
     - ``0.001``
     - Single bond-order cutoff for three- and four-body terms.
   * - ``thb_cutsq``
     - ``1e-5``
     - Product bond-order cutoff for three-body valence angles.
   * - ``nonb_low``
     - ``gp[11]``
     - Lower taper radius in Å for nonbonded and QEq interactions. Defaults to ``gp[11]`` from the force-field file (typically ``0.0``).
   * - ``nonb_cut``
     - ``gp[12]``
     - Upper cutoff radius in Å for nonbonded and QEq interactions. Defaults to ``gp[12]`` from the force-field file (typically ``10.0``).
   * - ``tabulate``
     - ``4096``
     - Number of grid points for the 1D cubic Hermite lookup table of vdW, Coulomb, and QEq pair functions (``0`` disables tabulation and evaluates analytic expressions directly).
   * - ``max_nbrs``
     - ``600``
     - Initial nonbonded neighbor capacity per atom on the GPU (automatically grown on demand if exceeded).
   * - ``max_bonds``
     - ``32``
     - Initial covalent bond capacity per atom on the GPU (automatically grown on demand if exceeded).
   * - ``max_hbonds``
     - ``128``
     - Initial candidate hydrogen-bond capacity per hydrogen atom on the GPU (automatically grown on demand if exceeded).

Molecular dynamics
------------------

Load the wrapper file with :ref:`potential <kw_potential>` in ``run.in``.
To output real-time QEq atomic charges alongside coordinates, pass ``charge`` to ``dump_xyz`` (or ``dump_netcdf``)::

   potential reaxff.txt
   velocity 300
   time_step 0.25
   ensemble nvt_nhc 300 300 100
   dump_xyz 100 dump.xyz force potential charge
   run 10000

Notes
-----

* **Timestep:** Because ReaxFF includes stiff covalent and bond-order derivatives (especially for hydrogen-containing systems), a short timestep of ``0.1``--``0.25`` fs is recommended for stable integration.
* **Precision:** ``precision single`` is the default and offers higher GPU throughput while using overflow-safe bond-order and valence-angle math. Use ``precision double`` when high-precision energy, force, or virial evaluation is required.
* **Minimum box size:** Along every periodic direction, the box thickness must be at least :math:`2(r_c + 1\,\text{\AA})` (for example, :math:`22\,\text{\AA}` when ``nonb_cut`` is ``10.0`` Å); smaller periodic cells raise an input error and should be expanded with :ref:`replicate <kw_replicate>`.
* **Buffer capacities:** ``max_nbrs``, ``max_bonds``, and ``max_hbonds`` set the initial GPU allocation per atom; if any capacity is exceeded during a simulation, :program:`GPUMD` automatically doubles the buffer and retries the step without silently dropping interactions.
* **Per-atom virial and heat current:** Total stress/virial (for example in NPT or thermodynamic output) is supported for all periodic and non-periodic simulations. Exact per-atom virial and heat-current diagnostics are supported for fixed-charge runs (``qeq 0``, periodic or non-periodic) and for dynamic QEq runs (``qeq 1``) in non-periodic systems (``pbc 0 0 0``); requesting per-atom virial or heat-current output for periodic ``qeq 1`` systems reports an error rather than returning inconsistent per-atom virials.
* **Electric field:** ``add_efield`` is not currently supported with ReaxFF and raises an input error if specified in ``run.in``.
