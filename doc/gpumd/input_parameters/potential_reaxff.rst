.. _reaxff:
.. index::
   single: ReaxFF potential
   single: Reactive force field

ReaxFF potential
================

Use ReaxFF for systems in which bonds can form and break [Chenoweth2008]_.
Pass a configuration file to :ref:`potential <kw_potential>`.
The configuration names a standard ``ffield.reax`` parameter file and sets the simulation options.

File format
-----------

::

   reaxff <N> <symbols...>
   ffield <path>

List 1 to 32 elements present in the force field.
For a relative ``ffield`` path, GPUMD searches the working directory first and then the directory of the configuration file.
Use one keyword and one value per line below the header.
Text following ``#`` is a comment.

Omit any of the following settings to use its default.

.. list-table::
   :header-rows: 1
   :widths: 23 19 58

   * - Keyword
     - Default
     - Meaning
   * - ``precision``
     - ``single``
     - Use ``single`` or ``double`` precision for forces and charge equilibration (QEq).
   * - ``qeq``
     - ``1``
     - Use dynamic charge equilibration (``1``) or fixed charges (``0``).
   * - ``qeq_tol``
     - ``1e-6``
     - Positive relative residual tolerance for QEq.
   * - ``qeq_maxiter``
     - ``200``
     - Maximum number of iterations per QEq solve.
   * - ``qeq_check_freq``
     - ``4``
     - Number of iterations between convergence checks (at least 1).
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
     - Single bond-order threshold for three- and four-body terms.
   * - ``thb_cutsq``
     - ``1e-5``
     - Bond-order product threshold for three-body angles.
   * - ``nonb_low``
     - Force field
     - Start of the taper for nonbonded and QEq interactions in Å.
   * - ``nonb_cut``
     - Force field
     - Outer cutoff for nonbonded and QEq interactions in Å.
   * - ``tabulate``
     - ``4096``
     - Number of grid points for tabulated pair functions. Set to zero for direct evaluation.
   * - ``max_nbrs``
     - ``600``
     - Maximum number of nonbonded neighbors per atom.
   * - ``max_bonds``
     - ``32``
     - Maximum number of covalent bonds per atom.
   * - ``max_hbonds``
     - ``128``
     - Maximum number of hydrogen-bond candidates per hydrogen atom.

Use ``0 <= nonb_low < nonb_cut``.
Increase the neighbor or bond limits if a dense system exceeds them.

Examples
--------

For a C–H–O force field, write these two lines in ``reaxff.txt``.

::

   reaxff 3 C H O
   ffield ffield.reax.CHO_2008

Use the following commands in ``run.in`` to write the QEq charges every 100 steps.

::

   potential reaxff.txt
   velocity 300
   time_step 0.25
   ensemble nvt_nhc 300 300 100
   dump_xyz 100 dump.xyz force potential charge
   run 10000

Notes
-----

* With ``qeq 1``, charges equilibrate at each force evaluation under a zero total charge constraint.
  With ``qeq 0``, charges come from the ``charge`` column of :ref:`model_xyz` and default to zero.
  Both :ref:`dump_xyz <kw_dump_xyz>` and :ref:`dump_netcdf <kw_dump_netcdf>` accept ``charge``.
* Start with a time step of 0.1–0.25 fs, especially for systems containing hydrogen.
* Let :math:`r_c` be the largest of ``nonb_cut``, ``bond_cut`` and ``hbond_cut``.
  Each periodic cell thickness must be at least :math:`2(r_c+1\,\text{\AA})`.
  For :math:`r_c=10\,\text{\AA}`, use a thickness of at least 22 Å.
* The per-atom virials sum to the total virial used for pressure and NPT dynamics.
  Their decomposition gives an inexact microscopic heat current, so avoid heat-transport calculations with ReaxFF.
* ReaxFF does not support :ref:`add_efield <kw_add_efield>`.
