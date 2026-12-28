.. _potential_nep:
.. index::
   single: NEP models in gpumd

NEP models
==========

Use :ref:`potential <kw_potential>` to load a trained NEP energy model [Song2024]_.

File format
-----------

The :ref:`nep.txt <nep_txt>` file must use ``format_version 1`` and one hidden layer.
The ``model`` field identifies the variant (``nep`` for standard NEP).
If GPUMD prints an active type list at startup, use that order for type indices in ``run.in``.
The list preserves the model's element order but can skip unused elements.

In standard NVT and NPT runs, ``nep_temperature`` follows the target temperature schedule in K.
In NVE it uses the previous run's final target temperature, or 0 K for the first run.

.. _nep_long_range_models:

Long-range models
^^^^^^^^^^^^^^^^^

Use ``pbc="T T T"`` in :ref:`model.xyz <model_xyz>` for bulk systems and all ``nep_vdw`` calculations.
Use :ref:`kspace <kw_kspace>` to select PPPM (default) or Ewald summation.

The charge models ``qnep1``, ``qnep2``, ``qnep3`` and ``qnep3_vdw`` [Fan2026]_ enforce charge neutrality.
For slabs these models also support ``pbc="T T F"``.
Place the first two cell vectors in the xy plane and the third along positive z.
Keep all atoms within :math:`0 \le z < L_z` and leave a vacuum gap
:math:`L_z-(z_{\max}-z_{\min})` larger than the largest radial cutoff in the full model file.
Check convergence with respect to the vacuum thickness.
The electrostatic sum includes the slab correction [Yeh1999]_.
The dispersion sum in ``qnep3_vdw`` remains three-dimensional.

.. _nep_spin_runtime:

NEP-spin
^^^^^^^^

For ``model nep_spin`` [ChenSpin2026]_, use a single potential and provide Cartesian magnetic moments
as ``spin:R:3`` in :ref:`model.xyz <model_xyz>`.
For minimization, use :ref:`Spin FIRE <spin_fire_minimize>`.
Use ``ensemble nve`` or ``ensemble nvt_nhc`` to evolve the lattice at fixed magnetic moments.
For spin dynamics, choose :ref:`SIB <kw_ensemble_sib>` for fixed magnitudes,
:ref:`TSPIN <kw_ensemble_tspin>` for Cartesian spin coordinates or
:ref:`GLSD <kw_ensemble_glsd>` for variable magnitudes.
For phonon, elastic, cohesive-energy and Green–Kubo heat-current calculations, use a potential without spin degrees of freedom.

Examples
--------

This NEP-spin run keeps the magnetic moments fixed and saves them with the magnetic forces every 100 steps.

::

   potential nep.txt
   velocity 300
   time_step 1
   ensemble nve
   dump_xyz 100 trajectory.xyz spin mforce
   run 10000

Notes
-----

For qNEP slabs, omit ``dftd3``, ``compute_hac``, ``compute_hnemd``, ``compute_hnemdec``,
``compute_shc``, ``compute_gkma``, ``compute_hnema``, ``compute_viscosity``, ``dump_shock_nemd``
and the ``jp`` quantity of ``compute``.

Use tensor models with :ref:`dump_dipole <kw_dump_dipole>` or :ref:`dump_polarizability <kw_dump_polarizability>`.
