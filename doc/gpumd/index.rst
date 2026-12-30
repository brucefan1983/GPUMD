.. _gpumd_executable:
.. index::
   single: gpumd executable

gpumd executable
****************

The ``gpumd`` executable runs molecular dynamics simulations and performs static calculations using an interatomic potential.

For a molecular dynamics simulation:

1. Prepare :ref:`model.xyz <model_xyz>` with the simulation cell, atomic positions, and any required per-atom properties.
2. Choose an interaction model and load its files with :ref:`potential <kw_potential>` in ``run.in``.
3. Write the simulation protocol in :ref:`run.in <run_in>`, including the ensemble, time step, measurements, and output commands.
   For example, use :ref:`dump_thermo <kw_dump_thermo>` to write :ref:`thermo.out <thermo_out>`.
4. Run ``gpumd`` in the input directory and inspect the selected :doc:`output files <output_files/index>`.

Try the `silicon example <https://github.com/brucefan1983/GPUMD/tree/master/examples/gpumd_dynamic>`_ or see the :ref:`two-stage example <multiple_runs>` for equilibration and production.

For static calculations, see :ref:`energy minimization <kw_minimize>`, :ref:`elastic constants <kw_compute_elastic>`, and :ref:`phonon dispersions <kw_compute_phonon>`.
To continue a simulation from a saved configuration, see :ref:`restart.xyz <restart_xyz>`.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   input_files/index
   input_parameters/index
   output_files/index
