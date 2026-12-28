.. index::
   single: nep output files

Output files
============

At each :ref:`output_interval <kw_output_interval>` (default 100 generations), training appends to :ref:`loss.out <loss_out>`, updates the console report and overwrites :ref:`nep.txt <nep_txt>` and :ref:`nep.restart <nep_restart>`.
See :ref:`save_potential <kw_save_potential>` for numbered snapshots.

* Training overwrites ``*_train.out`` every 1000 generations and ``*_test.out`` at each report if ``test.xyz`` is present.
* :ref:`Prediction <kw_prediction>` overwrites ``*_train.out`` and optionally appends to :ref:`descriptor.out <descriptor_out>`.

Prediction files follow :ref:`input file order <train_test_xyz>` across all batches.
Within each structure, atomic rows follow atom order.
The model determines the available quantities.

.. list-table::
   :header-rows: 1
   :widths: 31 69

   * - Model
     - Prediction files (``*`` stands for ``train`` or ``test``)
   * - All energy models
     - :ref:`energy_*.out <energy_out>`, :ref:`force_*.out <force_out_nep>`, :ref:`virial_*.out <virial_out>`, :ref:`stress_*.out <stress_out>`
   * - NEP-spin
     - Also :ref:`mforce_*.out <mforce_out_nep>`
   * - Charge models
     - Also :ref:`charge_*.out <charge_out>` and, with BEC labels, :ref:`bec_*.out <bec_out>`
   * - Tensor models
     - :ref:`dipole_*.out <nep_dipole_out>` or :ref:`polarizability_*.out <nep_polarizability_out>`

.. toctree::
   :maxdepth: 1
   :caption: Contents

   loss_out
   nep_txt
   nep_restart
   energy_out
   force_out
   mforce_out
   virial_out
   stress_out
   dipole_out
   polarizability_out
   charge_out
   bec_out
   descriptor_out
