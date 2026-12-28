.. _potential_ilp:
.. index::
   single: Interlayer potentials
   single: NEP+ILP
   single: SW+ILP
   single: Tersoff+ILP

Interlayer potentials
=====================

Combine an interlayer potential (ILP) [Ouyang2018]_ [Ouyang2020]_ with NEP, Stillinger-Weber or Tersoff within each layer.
Give the ILP file first.

File format
-----------

.. _ilp_potential_form:

ILP parameters
^^^^^^^^^^^^^^

Choose the ILP header that matches the intralayer potential.

::

   nep_ilp <N> <elements>
   <layer_method> <sublayer_method>

::

   sw_ilp <N> <elements>

::

   tersoff_ilp <N> <elements>
   <layer_method>

Use :ref:`grouping methods <grouping_methods>` in ``model.xyz`` to label sheets (layers) and their atomic planes (sublayers).
For example, a MoS\ :sub:`2` sheet has three sublayers (S, Mo, S).
For ``sw_ilp``, grouping methods 0 and 1 identify layers and sublayers, respectively.

Supply :math:`N^2` ordered pair rows in header order, varying the second index fastest.

::

   beta alpha delta epsilon C d sR reff C6 S rcut1 rcut2

Give ``beta``, ``delta``, ``reff``, ``rcut1`` and ``rcut2`` in Å.
Use meV for ``epsilon`` and ``C`` and meV Å\ :sup:`6` for ``C6``.
``S`` scales all three energy parameters.
Use nonnegative cutoffs ``rcut1`` for local surface normals and ``rcut2`` for interlayer interactions.
The largest ``rcut2`` must be positive and cover all ``rcut1`` values and intralayer cutoffs.
In each periodic direction the cell thickness must exceed twice the largest ``rcut2``.

.. _nep_ilp:

NEP+ILP
^^^^^^^

For ``nep_ilp`` [Bu2026]_, use up to seven atom types.
The mapping file assigns one model per NEP group.

::

   <nep_group_method> <number_of_models> <model_files...>
   <number_of_groups>
   <model_for_group_0>
   <model_for_group_1>
   ...

Number groups and models from zero.
The NEP grouping can differ from the layer grouping, but all atoms in a layer must use the same model.
Use paths without whitespace. Relative paths start in the working directory.
Each :ref:`NEP file <nep_txt>` must cover its assigned elements and use ``model nep``, one hidden layer, uniform cutoffs and no ZBL.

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

For an h-BN layer and a MoS\ :sub:`2` layer, load the ILP and mapping files together.

::

   potential BNMoS.ilp map.nep

Start ``BNMoS.ilp`` with this header and append 16 pair rows.

::

   nep_ilp 4 B N Mo S
   0 1

Method 0 identifies layers and NEP groups. Method 1 identifies sublayers.
In ``map.nep``, group 0 uses ``BN.nep`` and group 1 uses ``MoS.nep``.

::

   0 2 BN.nep MoS.nep
   2
   0
   1

Notes
-----

For graphene, ``nep_ilp`` can use one grouping method for both layers and sublayers.
To share one model, list its file once and assign model 0 to every NEP group.
