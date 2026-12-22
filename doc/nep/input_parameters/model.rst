.. _kw_model:
.. index::
   single: model (keyword in nep.in)

``model``
=============

This keyword selects the model used for training or prediction.

Syntax
------

::

  model <name>

Parameters
----------

The names match the ``model`` field in ``nep.txt``. If ``model`` is omitted,
the default is ``nep``.

.. list-table::
   :header-rows: 1

   * - Name
     - Model
   * - ``nep``
     - Standard energy NEP
   * - ``nep_dipole``
     - TNEP dipole
   * - ``nep_polarizability``
     - TNEP polarizability
   * - ``nep_temperature``
     - Temperature-dependent NEP
   * - ``nep_spin``
     - Spin-dependent energy NEP
   * - ``qnep1``
     - Charge NEP with real- and reciprocal-space electrostatics
   * - ``qnep2``
     - Charge NEP with reciprocal-space electrostatics
   * - ``qnep3``
     - ``qnep2`` with charge self-energy correction
   * - ``nep_vdw``
     - NEP with learned long-range vdW
   * - ``qnep3_vdw``
     - ``qnep3`` with learned long-range vdW

Specify ``model`` at most once.

For ``model nep_spin``, :ref:`spin_version <kw_spin_version>` is optional and
defaults to ``1``. If specified, ``spin_version`` requires an explicit
``model nep_spin`` line. The two lines may appear in either order.

See :ref:`flip_charge <kw_flip_charge>` for the restart option.

Output
------

None.

Examples
--------

::

  model nep

Notes
-----

.. _nep_long_range_models:

Long-range models
^^^^^^^^^^^^^^^^^

The models ``qnep1``, ``qnep2``, and ``qnep3`` [Fan2026]_ predict environment-dependent atomic charges in addition to the local NEP energy.
The ``qnep1`` and ``qnep2`` models follow the approaches of Song et al. [Song2024b]_ and Cheng [Cheng2025]_, respectively.
For periodic systems, their electrostatic contributions are

.. math::

   E_{\mathrm{el}}^{\mathrm{qnep1}} &= E_{\mathrm{real}}+E_{\mathrm{k}}+E_{\mathrm{self}},\\
   E_{\mathrm{el}}^{\mathrm{qnep2}} &= E_{\mathrm{k}},\\
   E_{\mathrm{el}}^{\mathrm{qnep3}} &= E_{\mathrm{k}}+E_{\mathrm{self}}.

Here, :math:`E_{\mathrm{real}}` and :math:`E_{\mathrm{k}}` are the real- and reciprocal-space Ewald terms.
The correction :math:`E_{\mathrm{self}}=-k_{\mathrm e}\alpha\sum_i q_i^2/\sqrt{\pi}` removes the charge self interaction, where :math:`k_{\mathrm e}` is the Coulomb prefactor and :math:`\alpha` is the Ewald splitting parameter.
In ``qnep2`` and ``qnep3``, the local NEP energy represents the remaining short-range interactions.

The ``nep_vdw`` model predicts environment-dependent dispersion coefficients and adds the long-range part of the attractive :math:`r^{-6}` interaction.
For periodic systems, this part is evaluated in reciprocal space with its self interaction removed; the local NEP energy describes the short-range interactions.
The ``qnep3_vdw`` model combines this dispersion contribution with the charge contribution used by ``qnep3``.

Training data
~~~~~~~~~~~~~

Use the energy, force, and optional virial or stress labels described in :ref:`train.xyz and test.xyz <train_test_xyz>`.
Atomic charge and dispersion-coefficient labels are not required.
For the charge models, ``charge=`` specifies the total charge of each structure in units of e and defaults to zero.
Optional ``bec:R:9`` labels provide target Born effective charges.
Fitting Born effective charges is usually appropriate for a single material in a single phase, since a constant high-frequency dielectric constant is assumed for the whole training dataset.
The weights of the total-charge and Born-effective-charge loss terms are set by :ref:`lambda_q <kw_lambda_q>` and :ref:`lambda_z <kw_lambda_z>`, respectively.

Boundary conditions and MD use
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For training and prediction with ``nep``, all five long-range models support fully periodic (``pbc="T T T"``, default) and fully nonperiodic (``pbc="F F F"``) structures.
Nonperiodic structures use direct summation.
For MD with ``gpumd``, all five models support fully periodic cells on a single GPU
or with :ref:`spatial partitioning across GPUs <gpumd_spatial_partitions>`.
The charge models enforce zero total charge during MD.

The four charge models also support neutral slabs (``pbc="T T F"``) in both ``nep`` and ``gpumd`` (see :ref:`train.xyz and test.xyz <train_test_xyz>` for the slab geometry).
The electrostatic energy includes the Yeh--Berkowitz slab correction [Yeh1999]_:

.. math::

   E_{\mathrm{YB}} = \frac{2\pi k_{\mathrm e}}{V}\left(\sum_i q_i z_i\right)^2.

Here, :math:`q_i` are the charge-neutralized effective charges and :math:`V` is the cell volume including vacuum.
The reciprocal-space sums remain three-dimensional, including the dispersion sum in ``qnep3_vdw``.
Use reference labels consistent with the slab boundary conditions and converge the vacuum thickness.
Slab virials correspond to deformations preserving the slab geometry, and stresses use the full cell volume.

Load the trained model in ``run.in`` using the :ref:`potential keyword <kw_potential>`::

  potential nep.txt

The model is selected from the contents of ``nep.txt``.
The :ref:`kspace keyword <kw_kspace>` selects PPPM (the default) or Ewald summation for the reciprocal-space charge and dispersion contributions.
