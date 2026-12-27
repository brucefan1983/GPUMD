.. _reaxff:
.. index::
   single: ReaxFF potential
   single: Reactive force field

ReaxFF potential
================

Use ReaxFF for systems in which bonds can form and break [Chenoweth2008]_.
Specify the ``ffield.reax`` parameter file and any options in a configuration file.

File format
-----------

::

   reaxff <N> <symbols...>
   ffield <path>

List 1 to 32 elements from a force field with up to 64 atom types.
Use a ``ffield`` path without whitespace.
GPUMD resolves relative paths first in the working directory, then in the configuration file's directory.
Below the header, give one keyword and value per line. A ``#`` starts a comment.

The following settings are optional.

.. list-table::
   :header-rows: 1
   :widths: 23 19 58

   * - Keyword
     - Default
     - Meaning
   * - ``precision``
     - ``single``
     - Precision for forces and charge equilibration (QEq), ``single`` or ``double``.
   * - ``qeq``
     - ``1``
     - Equilibrate charges (``1``) or use fixed charges (``0``).
   * - ``qeq_tol``
     - ``1e-6``
     - Positive relative residual tolerance for QEq.
   * - ``qeq_maxiter``
     - ``200``
     - Maximum iterations per QEq solve (at least 1).
   * - ``qeq_check_freq``
     - ``4``
     - Iterations between convergence checks (at least 1).
   * - ``lgvdw``
     - ``0``
     - Set to ``1`` for low-gradient dispersion with a matching ``lg`` force field.
   * - ``bond_cut``
     - ``5.0``
     - Positive bond-order cutoff in Å.
   * - ``hbond_cut``
     - ``7.5``
     - Hydrogen-bond cutoff in Å. Set to zero to disable hydrogen bonds.
   * - ``thb_cut``
     - ``0.001``
     - Threshold for individual bond orders in three- and four-body terms and for the product of all three bond orders in four-body terms.
   * - ``thb_cutsq``
     - ``1e-5``
     - Threshold for the product of both bond orders in three-body terms.
   * - ``nonb_low``
     - Force field
     - Start of the taper for nonbonded and QEq interactions in Å.
   * - ``nonb_cut``
     - Force field
     - Outer cutoff for nonbonded and QEq interactions in Å.
   * - ``tabulate``
     - ``4096``
     - Intervals per pair table. Use zero for direct evaluation.
   * - ``max_nbrs``
     - ``600``
     - Maximum QEq neighbors per atom within ``nonb_cut``.
   * - ``max_bonds``
     - ``32``
     - Maximum covalent bonds per atom.
   * - ``max_hbonds``
     - ``128``
     - Maximum hydrogen-bond candidates per hydrogen atom.

Use ``0 <= nonb_low < nonb_cut``.
Increase the neighbor or bond limits if a dense system exceeds them.

Examples
--------

This ``reaxff.txt`` selects a C–H–O force field.

::

   reaxff 3 C H O
   ffield ffield.reax.CHO_2008

These commands in ``run.in`` write QEq charges every 100 steps.

::

   potential reaxff.txt
   velocity 300
   time_step 0.25
   ensemble nvt_nhc 300 300 100
   dump_xyz 100 dump.xyz force potential charge
   run 10000

Notes
-----

* QEq enforces zero total charge at each force evaluation.
  With ``qeq 0``, supply ``charge`` in :ref:`model_xyz` (default zero).
  To save charges, use ``charge`` in :ref:`dump_xyz <kw_dump_xyz>` or :ref:`dump_netcdf <kw_dump_netcdf>`.
* Start with a time step of 0.1–0.25 fs, especially for systems containing hydrogen.
* Let :math:`r_c` be the largest of ``nonb_cut``, ``bond_cut`` and ``hbond_cut``.
  Each periodic cell thickness must be at least :math:`2(r_c+1\,\text{\AA})`.
* Avoid heat-transport calculations with ReaxFF. The per-atom virials give an inexact heat current.
* ReaxFF does not support :ref:`add_efield <kw_add_efield>`.
