.. _potential_nep:
.. index::
   single: NEP models in gpumd

NEP models
==========

Load a trained NEP energy model with a single filename.
The same command applies to standard NEP [Song2024]_, temperature-dependent NEP, long-range models and NEP-spin.

File format
-----------

Use :ref:`nep.txt <nep_txt>` with ``format_version 1`` and one hidden layer.
The last two values on the ``cutoff`` line give the radial and angular neighbor limits per atom.
The ``model`` field is ``nep`` for standard NEP and ``nep_temperature`` for a temperature-dependent model.
In standard NVT and NPT runs, the latter follows the target temperature schedule in K.
An NVE run keeps the preceding final target temperature, or 0 K if it is the first run.

.. _nep_long_range_models:

Long-range models
^^^^^^^^^^^^^^^^^

Use a fully periodic cell for ``nep_vdw`` or any of the four charge models
(``qnep1``, ``qnep2``, ``qnep3`` and ``qnep3_vdw``) [Fan2026]_.
GPUMD enforces charge neutrality during MD.
Use :ref:`kspace <kw_kspace>` to choose between PPPM (default) and Ewald summation.

The charge models also support neutral slabs with ``pbc="T T F"`` in :ref:`model.xyz <model_xyz>`.
Place the first two cell vectors in the xy plane and the third along positive z.
Keep all atoms within :math:`0 \le z < L_z` and leave a vacuum gap
:math:`L_z-(z_{\max}-z_{\min})` larger than the maximum radial cutoff.
Check convergence with respect to the vacuum thickness.
The electrostatic sum includes the slab correction [Yeh1999]_.
The dispersion sum in ``qnep3_vdw`` remains three-dimensional.

.. _nep_spin_runtime:

NEP-spin
^^^^^^^^

For ``model nep_spin`` [ChenSpin2026]_, use a single potential and provide Cartesian magnetic moments
as ``spin:R:3`` in :ref:`model.xyz <model_xyz>`.
Use ``ensemble nve`` or ``ensemble nvt_nhc`` to evolve the lattice at fixed magnetic moments.
For spin dynamics, choose :ref:`SIB <kw_ensemble_sib>` for fixed magnitudes,
:ref:`TSPIN <kw_ensemble_tspin>` for Cartesian spin coordinates or
:ref:`GLSD <kw_ensemble_glsd>` for variable magnitudes.

Examples
--------

Run with fixed magnetic moments and save the moments and magnetic forces::

   potential nep.txt
   velocity 300
   time_step 1
   ensemble nve
   dump_xyz 100 trajectory.xyz spin mforce
   dump_restart 1000
   run 10000

To continue, use :ref:`restart.xyz <restart_xyz>` as ``model.xyz`` with the same model.

Notes
-----

For qNEP slabs, omit ``dftd3``, ``compute_hac``, ``compute_hnemd``, ``compute_hnemdec``,
``compute_shc``, ``compute_gkma``, ``compute_hnema``, ``compute_viscosity``, ``dump_shock_nemd``
and the ``jp`` quantity of ``compute``.

Use tensor models with :ref:`dump_dipole <kw_dump_dipole>` or :ref:`dump_polarizability <kw_dump_polarizability>`.
