.. _kw_potential:
.. _potentials:
.. index::
   single: potential (keyword in run.in)
   single: Interatomic potentials

``potential``
=============

Load an interatomic potential for molecular dynamics or static calculations.

Syntax
------

::

   potential <potential_file> [<additional_file>]

Parameters
----------

Use absolute paths or paths relative to the working directory.
The first line of ``potential_file`` lists the model family, the atom type count :math:`N` and :math:`N` distinct symbols.
The potential header must list every species present in :ref:`model.xyz <model_xyz>`.
Give both files on the same line when a second file is required.

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - Model
     - First file
     - Second file
   * - :ref:`NEP family <potential_nep>`
     - NEP model
     - —
   * - :ref:`Lennard-Jones, Tersoff, SW <potential_classical>`
     - Parameter file
     - —
   * - :ref:`EAM, ADP <potential_eam>`
     - Parameter file or table
     - —
   * - :ref:`MEAM <meam_potential>`
     - Descriptor file
     - —
   * - :ref:`Force constant potential <fcp>`
     - Driver file
     - —
   * - :ref:`Molecular force field <molecular_potential>`
     - Force-field file
     - Topology file
   * - :ref:`ReaxFF <reaxff>`
     - Configuration file
     - —
   * - :ref:`NEP+ILP <nep_ilp>`
     - ILP file
     - NEP mapping file
   * - :ref:`SW+ILP <sw_ilp>`
     - ILP file
     - SW parameters
   * - :ref:`Tersoff+ILP <tersoff_ilp>`
     - ILP file
     - Tersoff parameters
   * - :ref:`Deep Potential <use_dp_in_gpumd>`
     - Settings file
     - Frozen model
   * - :ref:`NNAP <use_nnap_in_gpumd>`
     - Settings file
     - NNAP model

See the `potential files in the GPUMD repository <https://github.com/brucefan1983/GPUMD/tree/master/potentials>`_ for examples.

Output
------

None.

Examples
--------

Load a trained NEP model.

::

   potential nep.txt

Load a molecular force field and its topology.

::

   potential chain.ff chain.top

Notes
-----

Load potentials after :ref:`replicate <kw_replicate>` (if used) and before the first static calculation, minimization or run.
To combine NEP models, use one ``potential`` per model followed by :ref:`potential_mode <kw_potential_mode>`.
List auxiliary models directly in :ref:`active <kw_active>` or :ref:`dump_observer <kw_dump_observer>`.

.. _external_potential_files:

For Deep Potential and NNAP, enable the interface at build time and list elements in model order.

* For an O–H Deep Potential model, put ``dp 2 O H`` in ``dp_settings.txt``.

  ::

     potential dp_settings.txt frozen_model.pb

* For a Cu–Zr NNAP model, put ``nnap 2 Cu Zr`` in ``nnap.txt``.

  ::

     potential nnap.txt CuZr-sphs.json

  For universal ZBL, replace ``nnap`` with ``nnap_zbl`` and add ``zbl <rc_inner> <rc_outer> [<zbl_factor>]`` on the next line.
  For fixed cutoffs in Å, use ``0 <= rc_inner < rc_outer``.
  With a positive ``zbl_factor``, the inner cutoff is zero.
  The outer cutoff is the sum of the covalent radii times ``zbl_factor``, capped at ``rc_outer``.

  Optionally append ``nn_max <count>`` to set the expected maximum neighbors per atom (1 to 819).

.. toctree::
   :maxdepth: 1
   :hidden:

   potential_nep
   potential_classical
   potential_eam
   potential_meam
   potential_fcp
   potential_molecular
   potential_reaxff
   potential_ilp
