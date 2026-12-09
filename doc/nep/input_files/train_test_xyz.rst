.. _train_test_xyz:
.. index::
   single: train.xyz (input file)
   single: test.xyz (input file)

``train.xyz`` and ``test.xyz``
==============================

The ``train.xyz`` file contains the training data for the construction of a :term:`NEP` model, while the optional ``test.xyz`` file contains the corresponding test data.
Both files use `extended xyz file format <https://github.com/libAtoms/extxyz>`_.
Each structure (or configuration or frame) occupies :math:`N+2` lines, where :math:`N` is the number of atoms in the structure.
Blank lines before, between, or after structures are ignored.
The training file must contain at least one structure.
Grouped magnetic-response data use a separate :ref:`response.xyz <response_xyz>` file.

Format for a single structure
-----------------------------

Line 1
^^^^^^
The first line should only contain one field, which is the number of atoms in the structure :math:`N`.

Line 2
^^^^^^

This line consists of a number of ``keyword=value`` pairs separated by spaces.
Spaces before and after ``=`` are allowed.
All the characters are case-insensitive.
``value`` can be a single item or a number of items enclosed by double quotes, such as ``keyword="value_1 value_2 value_3"``.
Here, the different values are separated by spaces and spaces after the left ``"`` and before the right ``"`` are allowed.
For example, one can write ``keyword=" value_1 value_2 value_3 "``.
Array fields read by the selected model must occur only once and contain exactly the documented number of values in double quotes.

Essentially any keyword is allowed, but we only read the following ones:

* ``lattice="ax ay az bx by bz cx cy cz"`` is mandatory and gives the cell vectors:

  .. math::
     
     \boldsymbol{a} &= a_x \boldsymbol{e}_x + a_y \boldsymbol{e}_y + a_z \boldsymbol{e}_z \\
     \boldsymbol{b} &= b_x \boldsymbol{e}_x + b_y \boldsymbol{e}_y + b_z \boldsymbol{e}_z \\
     \boldsymbol{c} &= c_x \boldsymbol{e}_x + c_y \boldsymbol{e}_y + c_z \boldsymbol{e}_z

* ``energy=energy_value`` such as ``energy=-123.4`` is mandatory and gives the target energy of the structure, which is :math:`-123.4` eV in this example.
* ``virial="vxx vxy vxz vyx vyy vyz vzx vzy vzz"`` is optional and gives the :math:`3\times3` virial tensor of the structure in eV.
  Positive and negative values represent compressed and stretched states, respectively.
  NEP-Spin does not assume that the virial tensor is symmetric.
* ``stress="sxx sxy sxz syx syy syz szx szy szz"`` is optional and gives the :math:`3\times3` stress tensor of the structure in eV/Å\ :math:`^3`.
  Positive and negative values represent stretched and compressed states, respectively.
  NEP-Spin rejects this field, even when ``virial`` is also present.
  For other models, if both ``virial`` and ``stress`` are present, the virial is used.
  During potential training, the two tensors must agree after conversion to per-atom virials, within :math:`10^{-3}` eV/atom for each independent component; otherwise training stops with an input error.
* ``weight=relative_weight`` is optional and gives the relative weight for the current structure in the total loss function.
* ``energy_weight=relative_weight`` is optional and defaults to 1. It multiplies the squared energy error for the current structure, in addition to the weighting specified by ``weight``.
* ``charge=total_charge`` is optional for ``qnep1``, ``qnep2``, ``qnep3``, and ``qnep3_vdw`` models. It gives the total charge of the structure in units of elementary charge e and defaults to 0.
* ``temperature=temperature_value`` is required for the ``nep_temperature`` model and gives the electronic temperature in kelvin.
* ``pbc="T T T"`` or ``pbc="F F F"`` specifies fully periodic or fully nonperiodic boundaries for the long-range models ``qnep1``, ``qnep2``, ``qnep3``, ``nep_vdw``, and ``qnep3_vdw`` (see :ref:`model <kw_model>`).
  The default is ``T T T``.
  The four charge models (``qnep1``, ``qnep2``, ``qnep3``, and ``qnep3_vdw``) additionally accept ``pbc="T T F"`` for neutral slabs in training and prediction.
  The lattice components :math:`a_z, b_z, c_x, c_y` must be exactly zero and :math:`c_z = L_z > 0`; the in-plane vectors need not be orthogonal.
  All atoms must lie within ``0 <= z < Lz``, with ``Lz - (zmax - zmin)`` greater than the maximum radial cutoff.
  The lattice must include the vacuum. Other mixed boundary conditions are not supported.
* ``name=label`` is optional and gives the structure a label, by which :ref:`ediff.in <ediff_in>` refers to it.
  Labels are matched case-insensitively for the letters A to Z and must be unique within a file.
  A label must not begin with ``#``, ``+`` or ``-``, or contain whitespace or any of ``* / = " ' { }``, and a structure has at most one ``name`` field.
  The field is read only when the keyword :ref:`lambda_d <kw_lambda_d>` is set, and a label that breaks these rules is then an input error.
* ``properties=property_name:data_type:number_of_columns`` is mandatory but only read the following items:
  
  * ``species:S:1`` chemical symbol in the periodic table (case-sensitive)
  * ``pos:R:3`` position vector
  * ``force:R:3`` or ``forces:R:3`` target force vector
  * ``force_weight:R:1`` weight of the atom in the force term of the loss function (optional).
    It must be finite and non-negative and defaults to 1, also for structures without this property in a file where other structures have it.
    It multiplies the squared force error of the atom, in addition to the weighting specified by ``weight`` and :ref:`force_delta <kw_force_delta>`.
    A weight of 0 removes the force of the atom from the loss function.
    The normalization by the number of atoms does not change.
    The weights are used only in the loss function during training: the force :term:`RMSE` values in :ref:`loss.out <loss_out>` and :ref:`force_train.out <force_out_nep>` are not weighted, and the property is not used in ``test.xyz`` or in :ref:`prediction <kw_prediction>` mode.
    This property replaces the former ``nep.in`` keyword ``type_weight``: a type weight :math:`w_t` corresponds to ``force_weight`` :math:`w_t^2` on all atoms of species :math:`t`.
  * ``bec:R:9`` target Born effective charge (:term:`BEC`) tensor (optional)
  * ``adipole:R:3`` or ``atomic_dipole:R:3`` target atomic dipole vector in the order :math:`x,y,z` (required for ``model nep_dipole`` with ``atomic_v 1``)
  * ``apol:R:9`` or ``atomic_polarizability:R:9`` target atomic polarizability tensor in the order :math:`xx,xy,xz,yx,yy,yz,zx,zy,zz` (required for ``model nep_polarizability`` with ``atomic_v 1``)
  * ``spin:R:3``, ``spins:R:3``, ``moment:R:3``, or
    ``moments:R:3`` Cartesian magnetic-moment vector in muB (required for
    ``model nep_spin``)
  * ``mforce:R:3`` target magnetic-force vector (optional). The aliases
    ``mforces``, ``force_mag``, ``forces_mag``, ``magnetic_force``, and
    ``magnetic_forces`` are also accepted.

  For atom types excluded by :ref:`spin_type <kw_spin_type>`, training, test
  and prediction readers set the effective spin to zero and ignore magnetic-force
  labels. The original files need no modification. Energy and atomic-force labels
  are preserved, and their positions remain part of the geometric environment.

* If a dipole model is to be trained, energy, virial, stress, and force will be ignored and one should additionally provide ``dipole="dx dy dz"``, which is the dipole vector of the structure.

* If a polarizability model is to be trained, energy, virial, stress, force, and dipole will be ignored and one should additionally provide ``pol="pxx pxy pxz pyx pyy pyz pzx pzy pzz"``, which is the polarizability tensor of the structure.

For atomic dipole or polarizability fitting, set :ref:`atomic_v <kw_atomic_v>` to ``1`` and provide the corresponding atomic property above.
The training reader also requires the global ``dipole`` or ``pol`` field on line 2 in this mode, although the loss is evaluated using the atomic targets.
Atomic targets are given directly, without division by the number of atoms.

Starting from line 3
^^^^^^^^^^^^^^^^^^^^

Each line should contain the same number of items, which are determined by the ``property`` keywords on line 2.
The ``properties`` field must occur once and contain complete ``name:type:number_of_columns`` triples with positive column counts.
Properties read by the selected model must have the documented type and column count and may appear only once, including aliases.

Units
-----
* Length and position are expected in units of Ångstrom.
* The energy is expected  in units of eV.
* Forces are expected in units of eV/Å.
* Virials are expected in units of eV. The corresponding stress is the negative of the virial divided by the cell volume.
* Dipole and polarizability can be in arbitrary units (such as the Hartree atomic units) as liked (and remembered) by the user.
* :term:`BEC` is in units of elementary charge e.
* Spin is in Bohr magnetons (muB), and magnetic force is in eV/muB.
  Magnetic force is the negative Cartesian derivative of energy with respect to spin.

Tips
----
* Long-range models use the boundary conditions specified by ``pbc`` as described above. Other models assume periodic boundary conditions in all directions.
  For periodic configurations, when the box thickness in a direction is smaller than twice the radial cutoff distance, the code internally replicates the box in that direction.
* The minimal number of atoms in a configuration is 1.
  The user is responsible for choosing a sensible reference energy when preparing the energy data.
  But this is not crucial as the absolute energies are not relevant in the present context.
* The energy and virial data refer to the total energy and virial for the system.
  They are not per-atom but per-cell quantities.
* The :term:`BEC` is optional. You can also have it only for some structures.
