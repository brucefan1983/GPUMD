Introduction
============

GPUMD (Graphics Processing Units Molecular Dynamics) is a general-purpose package for atomistic simulations on GPUs.
You can use an existing interatomic potential to study a material or train a potential on reference data and use it in a simulation.
GPUMD runs on NVIDIA and AMD GPUs. See :ref:`installation` for build instructions.

Main features
-------------

**Interatomic potentials.**
Choose a :ref:`potential <kw_potential>` for the elements, structures and physical conditions of interest.
GPUMD supports empirical potentials, molecular force fields and machine-learned neuroevolution potentials (:term:`NEP`).
The :ref:`NEP family <potential_nep>` includes models for systems with charge transfer, long-range dispersion and magnetic moments.

**Molecular dynamics.**
Choose an :ref:`ensemble <kw_ensemble>` to control temperature and pressure.
During a molecular dynamics (:term:`MD`) run you can measure :ref:`pair distributions <kw_compute_rdf>`, follow :ref:`atomic diffusion <kw_compute_msd>` or study the response of a material to :ref:`shock compression <kw_ensemble_shock_nemd>`.

**Static calculations and lattice dynamics.**
:ref:`Relax a structure <kw_minimize>` before calculating its :ref:`elastic constants <kw_compute_elastic>` or :ref:`phonon dispersion <kw_compute_phonon>`.
The normal modes of a simulation cell can also serve as input for modal analysis of heat transport.

**Heat transport.**
Calculate thermal conductivity from equilibrium fluctuations of the heat current with the :ref:`Green–Kubo method <kw_compute_hac>`.
For nonequilibrium MD, use :ref:`local heat baths <kw_ensemble_heat>` to establish a temperature gradient or a :ref:`homogeneous driving field <kw_compute_hnemd>` to induce a heat current in a periodic system.
Resolve the contributions of different frequencies with the :ref:`spectral heat current <kw_compute_shc>` or study individual vibrational modes with :ref:`GKMA <kw_compute_gkma>` and :ref:`HNEMA <kw_compute_hnema>`.

**Sampling and quantum effects.**
Combine :ref:`Monte Carlo trials <kw_mc>` with MD to sample changes in composition.
Use :ref:`replica exchange <replica_remd>` to explore a range of temperatures or pressures and :ref:`parallel replica dynamics <replica_prd>` to study rare transitions.
:ref:`Path-integral MD <kw_ensemble_pimd>` accounts for nuclear quantum effects.

**Spin dynamics.**
For magnetic materials, a NEP-spin model couples atomic motion to magnetic moments.
You can follow the :ref:`directions of the moments <kw_ensemble_sib>` at fixed magnitudes or allow :ref:`both directions and magnitudes <kw_ensemble_glsd>` to evolve.

**Model training.**
Fit :ref:`NEP models <kw_model>` to reference energies and atomic forces, or train separate models for dipoles and polarizabilities.
For electronic structure calculations, fit a :ref:`Neural Slater-Koster model <nesk_model>` to reference band energies.

.. raw:: latex

   \needspace{11\baselineskip}

Main programs
-------------

Run each program in the directory containing its input files.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Program
     - Task
     - Main input files
   * - :ref:`gpumd <gpumd_executable>`
     - Run MD or static calculations
     - :ref:`run.in <run_in>`, :ref:`model.xyz <model_xyz>` and potential files
   * - :ref:`nep <nep_executable>`
     - Train or evaluate a NEP model
     - :ref:`nep.in <nep_in>` and :ref:`train.xyz <train_test_xyz>`
   * - :ref:`nesk <nesk_executable>`
     - Train a tight-binding model or predict electronic bands
     - :ref:`nesk.in <nesk_in>` and :ref:`train.xyz <nesk_train_xyz>`

**Using an existing potential.**
Put the cell and atomic coordinates in ``model.xyz``.
In ``run.in``, load the potential and specify the calculation and outputs.
For example, the :ref:`two-stage simulation <multiple_runs>` equilibrates a system at 300 K before collecting data at constant energy.

**Training a potential for MD.**
Train an energy model with ``nep`` using structures with reference energies, forces and, when available, virials.
Use :ref:`prediction mode <kw_prediction>` to evaluate the model on independent structures representative of your intended simulations.
Load the resulting :ref:`nep.txt <nep_txt>` with the :ref:`potential <kw_potential>` command in ``run.in``.

**Electronic structure.**
The ``train.xyz`` file for ``nesk`` specifies the k-points for each structure and, for training, the reference bands at those points.
To :ref:`predict bands <kw_nesk_prediction>` for a new structure, supply the saved :ref:`nesk.txt <nesk_txt>` model, the structure and the desired k-points.

Examples and tutorials
----------------------

The `silicon example <https://github.com/brucefan1983/GPUMD/tree/master/examples/gpumd_dynamic>`_ runs MD at 300 K with a supplied NEP model.
See the `example collection <https://github.com/brucefan1983/GPUMD/tree/master/examples>`_, `potential library <https://github.com/brucefan1983/GPUMD/tree/master/potentials>`_ and `GPUMD tutorials <https://github.com/brucefan1983/GPUMD-Tutorials>`_ for other systems and applications.
