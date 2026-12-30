.. index::
   single: nep output files

Output files
============

At each :ref:`output_interval <kw_output_interval>` (default 100 generations), training appends to :ref:`loss.out <loss_out>`, updates the console report and overwrites :ref:`nep.txt <nep_txt>` and :ref:`nep.restart <nep_restart>`.
See :ref:`save_potential <kw_save_potential>` for numbered snapshots.

* Training overwrites ``*_train.out`` every 1000 generations and ``*_test.out`` at each report if ``test.xyz`` is present.
* :ref:`Prediction <kw_prediction>` overwrites ``*_train.out`` and optionally appends to :ref:`descriptor.out <descriptor_out>`.

.. rubric:: Prediction files

In the filenames below, ``*`` stands for ``train`` or ``test``.
Rows follow :ref:`input order <train_test_xyz>` across batches and within each structure.
A column count of 3 + 3 means three predictions followed by three targets.

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 35 24 22 19

   * - File
     - One row per
     - Columns
     - Unit
   * - ``energy_*.out``

       .. _energy_out:
       .. index:: energy_train.out (output file), energy_test.out (output file)
     - Structure
     - 1 + 1
     - eV/atom
   * - ``force_*.out``

       .. _force_out_nep:
       .. index:: force_train.out (output file), force_test.out (output file)
     - Atom
     - 3 + 3
     - eV/Å
   * - ``virial_*.out``

       .. _virial_out:
       .. index:: virial_train.out (output file), virial_test.out (output file)
     - Structure
     - 6 + 6 or 9 + 9
     - eV/atom
   * - ``stress_*.out``

       .. _stress_out:
       .. index:: stress_train.out (output file), stress_test.out (output file)
     - Structure
     - 6 + 6
     - GPa
   * - ``mforce_*.out``

       .. _mforce_out_nep:
       .. index:: mforce_train.out (output file), mforce_test.out (output file)
     - Atom
     - 3 + 3
     - eV/muB
   * - ``charge_*.out``

       .. _charge_out:
       .. index:: charge_train.out (output file), charge_test.out (output file)
     - Atom
     - 1
     - e
   * - ``bec_*.out``

       .. _bec_out:
       .. index:: bec_train.out (output file), bec_test.out (output file)
     - Atom
     - 9 + 9
     - e
   * - ``dipole_*.out``

       .. _nep_dipole_out:
       .. index:: dipole_train.out (output file), dipole_test.out (output file)
     - Structure or atom
     - 3 + 3
     - Input units
   * - ``polarizability_*.out``

       .. _nep_polarizability_out:
       .. index:: polarizability_train.out (output file), polarizability_test.out (output file)
     - Structure or atom
     - 6 + 6
     - Input units

Vectors use ``x y z``, six-component tensors use ``xx yy zz xy yz zx``, and nine-component tensors use ``xx xy xz yx yy yz zx zy zz``.

**Energy models** write energy, force, virial and stress. Both tensors use six components for ordinary NEP.
For cell virial :math:`W` and volume :math:`V`, the stress output is :math:`W/V`, positive in compression and without kinetic contributions.
The input ``stress`` uses :math:`-W/V` in eV/Å³.
Missing virial and stress targets are marked ``-1e6``.

**NEP-spin** writes all nine virial components and reports stress as :math:`(W+W^\mathrm{T})/(2V)`.
Training writes magnetic forces only for structures with magnetic-force labels.
Prediction includes all atoms. Exclude the zero targets for unlabeled structures when computing errors.
Atoms excluded by :ref:`spin_type <kw_spin_type>` have zero predicted magnetic force.

**Charge models** write one predicted partial charge per atom before the uniform shift that enforces the specified total charge for electrostatics.
:term:`BEC` files are written if any input structure has ``bec`` labels.
Exclude the nine zero targets for each atom in unlabeled structures when computing errors.

.. _nep_tensor_files:

**Tensor models** write either dipoles or polarizabilities.
With :ref:`atomic_v 0 <kw_atomic_v>` (default), each structure has one row with predictions and targets divided by the atom count.
Missing targets in prediction mode are marked ``-1e6``.
``atomic_v 1`` writes direct atomic values, one row per atom.

.. toctree::
   :maxdepth: 1
   :hidden:

   loss_out
   nep_txt
   nep_restart
