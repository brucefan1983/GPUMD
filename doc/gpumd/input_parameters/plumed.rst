.. _kw_plumed:
.. index::
   single: plumed (keyword in run.in)

``plumed``
===================

Invoke the `PLUMED <https://www.plumed.org/>`_ plugin during a MD run.

Syntax
------

This keyword has the following format::

  plumed <plumed_file> <interval> <if_restart>

For whole-path biasing in path-integral simulations, append an explicit ``path_integral`` mode::

  plumed <plumed_file> 1 <if_restart> path_integral coordinate_mean
  plumed <plumed_file> 1 <if_restart> path_integral cv_mean [path_contraction <lambda>]

Parameters
----------

The ``plumed_file`` parameter is the name of the PLUMED input file.
The ``interval`` parameter is the interval (number of steps) of calling the PLUMED subroutines.
The ``if_restart`` parameter determines if the PLUMED plugin should restart its calculations, which includes appending to its output files, reading the previous biases, etc.

Output
------

PLUMED writes the files requested by its input script. ``if_restart`` controls its restart and append behavior.

Examples
--------

Example 1
^^^^^^^^^

To calculate the distance between atoms, one can add::

  plumed plumed.dat 1000 0

before the :ref:`run command <kw_run>`. The plumed.dat file, for example, may look like::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  FLUSH STRIDE=1
  DISTANCE ATOMS=1,2 LABEL=d1
  PRINT FILE=colvar ARG=d1

The output file created by PLUMED (the colvar file) will be updated every 1000 steps.

Example 2
^^^^^^^^^

To restrain the distance between atoms, one can add::

  plumed plumed.dat 1 0

before the :ref:`run command <kw_run>`. The plumed.dat file, for example, may look like::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  FLUSH STRIDE=1
  DISTANCE ATOMS=1,2 LABEL=d1
  RESTRAINT ARG=d1 AT=0.0 KAPPA=2.0 LABEL=restraint
  PRINT FILE=colvar ARG=d1,restraint.bias

Notes
-----

* Repeat this command before each run that needs it.

Requirements and specifications
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* This keyword requires an external package to operate.
  Instructions for how to set up the `PLUMED package <https://www.plumed.org/>`_ can be found :ref:`here <plumed_setup>`.
* Increasing the ``interval`` parameter will speed up your simulation if you only want PLUMED to calculate collective variables (CVs). But you have to set it to 1 if your simulation was biased by PLUMED.

Path-integral bias
------------------

Omitting ``path_integral`` preserves the existing classical-MD and analysis-only PLUMED behavior.
Appending ``path_integral`` couples a single PLUMED bias to the entire ring polymer while evaluating the physical potential on every bead.

Quick comparison of modes::

  plumed plumed.dat 1 0 path_integral cv_mean path_contraction 0
  plumed plumed.dat 1 0 path_integral cv_mean path_contraction 0.5
  plumed plumed.dat 1 0 path_integral cv_mean path_contraction 1
  plumed plumed.dat 1 0 path_integral coordinate_mean

Let :math:`P` denote the number of beads, :math:`c_i = P^{-1}\sum_{b=0}^{P-1} r_{b,i}` the image-consistent atomic centroid, and :math:`q_{b,i} = c_i + \lambda (r_{b,i} - c_i)` the contracted coordinate for :math:`\lambda \in [0, 1]`.
The physical potential always sees the uncontracted bead coordinates :math:`r_{b,i}`; only the coordinates passed to PLUMED are contracted.
The adapter unwraps each atom's beads relative to bead 0 (for both orthogonal and triclinic boxes) and rejects paths spanning half a periodic cell or more along any fractional coordinate.
For ``cv_mean``, omitting ``path_contraction`` defaults to :math:`\lambda = 1`.

* With ``coordinate_mean``, PLUMED receives one :math:`N`-atom centroid configuration :math:`c_i`, using standard 1-based atom indices ``1..N``.
* With ``cv_mean``, PLUMED receives :math:`P` contiguous blocks of :math:`N` logical atoms (:math:`P N` atoms total in the same box). PLUMED 1-based index ``b*N + i`` denotes physical atom ``i`` in zero-based bead ``b``. The per-bead CV averaging in ``cv_mean`` is defined explicitly in the PLUMED input file, and one bias is applied to the combined CV.

For example, with two beads of a two-atom system and ``path_contraction 0.5``::

  plumed plumed.dat 1 0 path_integral cv_mean path_contraction 0.5

the corresponding ``plumed.dat`` defines each bead block and averages them explicitly::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  d0: DISTANCE ATOMS=1,2
  d1: DISTANCE ATOMS=3,4
  s: COMBINE ARG=d0,d1 COEFFICIENTS=0.5,0.5 PERIODIC=NO
  b: RESTRAINT ARG=s AT=1.0 KAPPA=2.0
  PRINT ARG=s,b.bias FILE=COLVAR STRIDE=1

Supported ensembles and restrictions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Fixed-cell orthogonal or triclinic ``pimd`` (standard or ``eco``), ``rpmd``, and ``trpmd``. Fixed-cell runs may be fully periodic (``pbc="T T T"``) or fully nonperiodic (``pbc="F F F"``) if the PLUMED actions support the chosen boundary.
* Pressure-controlled ``pimd`` (Berendsen) and ``pimd_scr`` (stochastic cell rescaling) with isotropic, orthogonal (3-component), or triclinic (6-component) barostats. Pressure-controlled runs require a fully periodic box.
* Temperature ramps in ``pimd`` / ``pimd_scr``: when the initial and final temperatures differ, GPUMD does not pass a fixed ``setKbT`` to PLUMED, so temperature-dependent PLUMED actions (such as OPES or metadynamics) must specify an explicit ``TEMP`` in ``plumed.dat``.
* ``<if_restart>`` (0 or 1) is forwarded directly to PLUMED's standard ``setRestart`` interface, matching classical MD.
* Unsupported in ``path_integral`` mode: ``interval != 1``, mixed periodicity, ``fix`` or ``move`` atom groups, external box deformation (``deform``), adaptive timesteps, energy-dependent PLUMED actions, and multiple simultaneous ``path_integral`` PLUMED actions in the same run.

Force, energy, virial, and estimator conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The path adapter adds bias forces and bias virials directly into the per-bead arrays through GPUMD's existing ``setup_force`` / ``post_force`` hooks, leaving the PIMD integrator unchanged. Reported quantities therefore follow these conventions:

* **Bead forces** (``atom.force_beads`` and ``dump_beads`` force columns): **include the bias**.
  In GPUMD's scaled-temperature PIMD convention (:math:`H_{\mathrm{eff}} = H_{\mathrm{phys}} + P V_{\mathrm{bias}}`), each bead receives the pulled-back bias force

  .. math::

     F_{b,i}^{\mathrm{bias}} = -P \frac{\partial V_{\mathrm{bias}}}{\partial r_{b,i}}
     = \begin{cases}
       f_i^{\mathrm{PLUMED}}, & \text{coordinate\_mean}, \\
       P \lambda f_{b,i}^{\mathrm{PLUMED}} + (1 - \lambda)\sum_{b'=0}^{P-1} f_{b',i}^{\mathrm{PLUMED}}, & \text{cv\_mean},
     \end{cases}

  where :math:`f^{\mathrm{PLUMED}} = -\nabla_q V_{\mathrm{bias}}` are the forces returned by PLUMED on the logical atoms.
* **Potential energy** (``atom.potential_beads`` and ``PE`` in ``thermo.out``): **physical potential energy only** (:math:`P^{-1}\sum_b U(r_b)`). The scalar bias energy :math:`V_{\mathrm{bias}}` is reported by PLUMED itself, consistent with classical PLUMED runs in GPUMD.
* **Centroid-virial kinetic energy** (``KE_quantum`` in ``thermo.out``): evaluated by the PIMD integrator from total per-bead forces :math:`F_{b,i} = F_{b,i}^{\mathrm{phys}} + F_{b,i}^{\mathrm{bias}}`,

  .. math::

     K_{\mathrm{cv}} = \frac{3}{2} N k_{\mathrm{B}} T - \frac{1}{2P} \sum_{b=0}^{P-1} \sum_{i=1}^{N} (r_{b,i} - c_i) \cdot F_{b,i}.

  * For ``coordinate_mean`` and for ``cv_mean`` with :math:`\lambda = 0`, :math:`F_{b,i}^{\mathrm{bias}}` is identical across beads, so :math:`\sum_b (r_{b,i} - c_i) \cdot F_{b,i}^{\mathrm{bias}} = 0` identically and ``KE_quantum`` equals the pure physical centroid-virial kinetic energy.
  * For ``cv_mean`` with :math:`\lambda > 0`, ``KE_quantum`` includes the internal-mode bias contribution :math:`-\frac{1}{2}\sum_{b,i} \lambda (r_{b,i} - c_i) \cdot f_{b,i}^{\mathrm{PLUMED}}`, corresponding to the centroid-virial kinetic energy of the biased Hamiltonian.
* **Virial and pressure** (``atom.virial_beads``, stress columns in ``thermo.out``, and NPT barostats): **include the bias**.
  GPUMD's PIMD barostats scale atomic centroids while preserving internal bead displacements.
  With PLUMED's affine virial tensor :math:`W` (PLUMED sign convention) and internal contracted displacements :math:`u_{b,i} = q_{b,i} - c_i = \lambda (r_{b,i} - c_i)`, the total bias virial entering ``thermo.out`` and the native PIMD/PIMD_SCR barostats is the symmetric centroid-scaling virial tensor

  .. math::

     W_{\mathrm{bias}} = -\mathrm{sym}\!\left(W + \sum_{b=0}^{P-1}\sum_{i=1}^{N} u_{b,i} \otimes f_{b,i}^{\mathrm{PLUMED}}\right),

  which reduces to :math:`-\mathrm{sym}(W)` for ``coordinate_mean`` and for ``cv_mean`` with :math:`\lambda = 0`.
  In fixed-cell runs this pressure is diagnostic only; in NPT ``pimd`` / ``pimd_scr`` runs it enters the barostat directly.
