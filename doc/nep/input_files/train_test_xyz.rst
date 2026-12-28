.. _train_test_xyz:
.. index::
   single: train.xyz (input file)
   single: test.xyz (input file)

``train.xyz`` and ``test.xyz``
==============================

Use the `extended XYZ format <https://github.com/libAtoms/extxyz>`_ for training and prediction (``train.xyz``) and optional testing (``test.xyz``).
Supply at least one structure in ``train.xyz``.
Blank lines between structures are ignored.
Use :ref:`response.xyz <response_xyz>` for grouped magnetic responses.

Format for a single structure
-----------------------------

1. The number of atoms :math:`N \ge 1`.
2. A header of space-separated ``keyword=value`` pairs.
   Header keys are case-insensitive.
   Spaces around ``=`` are optional.
   Enclose arrays in double quotes and give each required array once with the exact number of entries.
3. :math:`N` atom rows. Each row must contain exactly the columns declared in ``properties``, in order, including any unused columns.

For example, one frame for energy and force training is::

  2
  lattice="6 0 0 0 6 0 0 0 6" energy=-5.0 properties=species:S:1:pos:R:3:force:R:3
  Si  1 1 1  0.1 0 0
  Si  3 1 1 -0.1 0 0

Required fields
---------------

Give ``lattice="ax ay az bx by bz cx cy cz"`` (three cell vectors in Å) and ``properties`` exactly once per header.
List the columns as colon-separated ``name:type:count`` triples with positive counts.
Include ``species:S:1`` (case-sensitive chemical symbol) and ``pos:R:3`` (Cartesian position in Å).
Use each recognized property only once, including aliases.

.. list-table::
   :header-rows: 1
   :widths: 31 30 39

   * - :ref:`Model <kw_model>`
     - Additional header fields
     - Additional atom columns
   * - All energy models
     - ``energy`` (total, eV)
     - ``force:R:3`` or ``forces:R:3`` (eV/Å)
   * - ``nep_temperature``
     - Also ``temperature`` (electronic, K)
     - As above
   * - ``nep_spin``
     - As for energy models
     - Also ``spin:R:3`` (Bohr magnetons)
   * - ``nep_dipole``
     - ``dipole="dx dy dz"``
     - ``adipole:R:3`` for ``atomic_v 1``
   * - ``nep_polarizability``
     - ``pol`` (nine components)
     - ``apol:R:9`` for ``atomic_v 1``

For :ref:`prediction <kw_prediction>`, the global ``dipole`` or ``pol`` header field is optional.
Energy models still require energy and forces, and ``atomic_v 1`` still requires atomic targets.

Use Cartesian order ``x y z`` for vectors and ``xx xy xz yx yy yz zx zy zz`` for nine-component tensors.
For dipoles and polarizabilities, choose consistent units.
For training with :ref:`atomic_v 1 <kw_atomic_v>`, keep the global header field and supply the atomic targets directly, without dividing by :math:`N`.
The aliases ``atomic_dipole`` and ``atomic_polarizability`` are accepted.

Virial and stress
-----------------

For energy models, optionally supply one of the following tensors in the header.

* ``virial`` gives the total cell virial :math:`W` in eV. Positive diagonal components indicate compression.
* ``stress`` gives :math:`\sigma=-W/V` in eV/Å³ for cell volume :math:`V`. Positive diagonal components indicate tension.
  The ``stress`` in :ref:`dump.xyz <dump_xyz>` has the opposite sign convention and includes a kinetic contribution.

If both fields are present, ``virial`` takes precedence.
During training the converted values must agree to :math:`10^{-3}` eV/atom per independent component.

NEP-spin accepts ``virial`` and rejects ``stress``, even when both are supplied.
Supply all nine components of :math:`W_{ij}=-\partial U/\partial F_{ji}` at unit deformation gradient :math:`F=I` with Cartesian spins held fixed.
This tensor can be asymmetric.
See :ref:`lambda_v <kw_lambda_v>` for the loss normalization.

Optional labels and weights
---------------------------

* For charge models, ``charge`` gives the total charge in units of :math:`e` (default 0).
  Use ``bec:R:9`` for atomic :term:`BEC` tensors in the same units, where available.
* For NEP-spin, ``spins``, ``moment`` and ``moments`` are aliases of ``spin``.
  Preserve the moment magnitudes, including zeros.
  Use ``mforce:R:3`` for the negative Cartesian derivative of energy with respect to the moment (:math:`\mathrm{eV}/\mu_\mathrm{B}`).
  Aliases are ``mforces``, ``force_mag``, ``forces_mag``, ``magnetic_force`` and ``magnetic_forces``.
  For elements excluded by :ref:`spin_type <kw_spin_type>`, the effective moment is zero and magnetic-force labels are ignored.
  These atoms still contribute to the geometry, energy and atomic forces.
* In the training loss, the header field ``weight`` (greater than 0 and at most 100) multiplies the structure's energy, force and virial residuals before squaring.
  The header field ``energy_weight`` further multiplies the squared energy error and weights the energy shift fitted to the training batch.
  The atom column ``force_weight:R:1`` multiplies each atom's squared force error in the training loss only.
  All three weights default to 1. Use finite, non-negative values for ``energy_weight`` and ``force_weight``.
* For :ref:`energy differences <kw_lambda_d>`, give each participating structure one unique ``name`` per file.
  Labels are case-insensitive for letters A through Z.
  Do not start a label with ``#``, ``+`` or ``-`` or include whitespace or any of ``* / = " ' { }``.

Boundary conditions
-------------------

Short-range models assume periodicity in all directions.
For long-range models, use ``pbc="T T T"`` (default) or ``pbc="F F F"`` for isolated structures with direct summation.

The four charge models also accept ``pbc="T T F"`` for neutral slabs in training and prediction.

* Set :math:`a_z=b_z=c_x=c_y=0` and :math:`c_z=L_z>0`. The in-plane vectors may be oblique.
* Keep all atoms in :math:`0\le z<L_z` with :math:`L_z-(z_\mathrm{max}-z_\mathrm{min})` greater than the maximum radial cutoff.
* Include the vacuum in :math:`V` when converting stress to virial.
  Use reference data consistent with the Yeh--Berkowitz correction [Yeh1999]_ and check convergence with vacuum thickness.
  The dispersion sum in ``qnep3_vdw`` remains three-dimensional.
