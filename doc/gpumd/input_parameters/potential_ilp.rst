.. _potential_ilp:
.. index::
   single: Interlayer potentials
   single: NEP+ILP
   single: SW+ILP
   single: Tersoff+ILP

Interlayer potentials
=====================

Use an interlayer potential (ILP) [Ouyang2018]_ [Ouyang2020]_ between layers
and NEP, Stillinger-Weber or Tersoff within each layer.
Give the ILP file first and the intralayer parameter or mapping file second.

File format
-----------

.. _ilp_potential_form:

ILP parameters
^^^^^^^^^^^^^^

Choose one of the following headers for the ILP file::

   nep_ilp <N> <elements>
   <layer_method> <sublayer_method>

::

   sw_ilp <N> <elements>

::

   tersoff_ilp <N> <elements>
   <layer_method>

The first line lists the number of atom types ``N`` and their symbols.
The other integers select :ref:`grouping methods <grouping_methods>` in ``model.xyz``.
Assign the same layer ID to atoms in one sheet.
Use a separate sublayer ID for each atomic plane within a sheet, for example
the three S, Mo and S planes of a MoS\ :sub:`2` layer.
For ``sw_ilp``, grouping methods 0 and 1 identify layers and sublayers, respectively.

After the header, supply :math:`N^2` rows for ordered pairs of types in the listed order,
with the second index changing fastest. Each row contains::

   beta alpha delta epsilon C d sR reff C6 S rcut1 rcut2

Give ``beta``, ``delta``, ``reff``, ``rcut1`` and ``rcut2`` in Å.
Use meV for ``epsilon`` and ``C`` and meV Å\ :sup:`6` for ``C6``.
``S`` scales all three energy parameters.
``rcut1`` sets the neighborhood for local surface normals and ``rcut2`` the interlayer cutoff.
The largest ``rcut2`` must cover all ``rcut1`` values and intralayer cutoffs.
In each periodic direction the cell thickness must exceed twice the largest ``rcut2``.

.. _nep_ilp:

NEP+ILP
^^^^^^^

For ``nep_ilp`` [Bu2026]_, use up to seven atom types.
Supply a mapping file with the layer grouping method, the number of NEP files and their names,
followed by the number of layers and one model index per layer::

   <layer_method> <number_of_models> <model_files>
   <number_of_layers>
   <model_for_layer_0>
   <model_for_layer_1>
   ...

Number models and layers from zero. Each :ref:`NEP file <nep_txt>` must cover the elements
in its assigned layers and use ``model nep``, one hidden layer, uniform cutoffs and no ZBL.

.. _sw_ilp:

SW+ILP
^^^^^^

For ``sw_ilp`` [Jiang2025]_, supply modified SW parameters [Jiang2015]_ [Jiang2019]_
in the element order of the ILP file. Start directly with the numerical data.

* One type requires one row ``epsilon lambda A B a gamma sigma cos0``.
* Two types require three rows ``A B a sigma gamma`` for pairs 00, 01 and 11,
  followed by eight rows ``lambda cos0`` for ordered triplets.
* Three types require nine ordered pair rows and 27 ordered triplet rows in the same formats.

For ordered pairs and triplets, vary the last index fastest.
Use Å for ``sigma``. For one type, give ``epsilon`` in eV.
For two or three types, ``A`` and ``lambda`` already include ``epsilon`` and are in eV.
The remaining parameters are dimensionless.

.. _tersoff_ilp:

Tersoff+ILP
^^^^^^^^^^^

For ``tersoff_ilp``, supply the :math:`N^3` parameter rows of
:ref:`Tersoff (1988) <tersoff_1988>` in the element order of the ILP file.
Omit the Tersoff header. Up to three atom types are supported.

Examples
--------

For an h-BN layer (group 0) and a MoS\ :sub:`2` layer (group 1), load the two files with::

   potential BNMoS.ilp map.nep

Start ``BNMoS.ilp`` with the following lines, followed by 16 pair rows::

   nep_ilp 4 B N Mo S
   0 1

Use grouping method 0 for layers and 1 for sublayers. Assign a model to each layer in ``map.nep``::

   0 2 BN.nep MoS.nep
   2
   0
   1

Notes
-----

For a stack of single-plane sheets such as graphene, ``nep_ilp`` can use the same
grouping method for layers and sublayers. To reuse one NEP model for every layer,
list its filename once and assign model index 0 to each layer.
