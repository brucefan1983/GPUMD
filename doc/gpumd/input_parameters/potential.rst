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

Give a relative or absolute path to the potential file.
Its first line specifies the model family, the number of atom types and the element symbols.
For NEP files, the ``model`` field selects the particular model.
Supply a second filename on the same line where indicated below.

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - Model
     - Potential file
     - Additional file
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

Load a trained NEP model::

   potential nep.txt

Load a molecular force field and its topology::

   potential forcefield.in topology.in

Notes
-----

To combine NEP models, give one ``potential`` command per model followed by :ref:`potential_mode <kw_potential_mode>`.
Supply auxiliary models directly to :ref:`active <kw_active>` or :ref:`dump_observer <kw_dump_observer>`.

.. _external_potential_files:

For external models, list the elements in the settings file in the order used by the model.

* For Deep Potential with the type map ``O H``, write ``dp 2 O H`` in ``dp_settings.txt`` and use::

     potential dp_settings.txt frozen_model.pb

* For NNAP with the type map ``Cu Zr``, write ``nnap 2 Cu Zr`` in ``nnap.txt`` and use::

     potential nnap.txt CuZr-sphs.json

  To add universal ZBL, start the settings file with ``nnap_zbl`` in place of ``nnap``.
  On the next line give ``zbl <rc_inner> <rc_outer> [<zbl_factor>]`` with cutoffs in Å.
  For fixed cutoffs, use ``0 <= rc_inner < rc_outer``.
  With a positive ``zbl_factor``, the inner cutoff is zero and the outer cutoff is the smaller of
  ``rc_outer`` and the sum of the two covalent radii multiplied by ``zbl_factor``.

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
