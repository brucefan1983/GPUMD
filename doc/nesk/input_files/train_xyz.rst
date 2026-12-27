.. _nesk_train_xyz:
.. index::
   single: train.xyz (NeSK input file)

``train.xyz``
=============

Supply at least one extended XYZ structure.
Atom and k-point counts can vary between structures.
Blank lines between structures are allowed.

Format for a single structure
-----------------------------

1. Write the positive atom count :math:`N` alone on the first line.
2. Give the header fields below on a single line, separated by spaces.
   Keys are case-insensitive and must be unique. Quote values containing spaces.
3. Write :math:`N` atom rows with exactly the columns declared by ``Properties``.

Cell and atoms
^^^^^^^^^^^^^^

* ``Lattice="ax ay az bx by bz cx cy cz"`` gives three cell vectors in Å. Use a cell with nonzero volume.
* ``Properties=species:S:1:pos:R:3`` specifies the element symbol and Cartesian coordinates in Å.
  Use these two properties once each in either order. Property names and type codes are case-sensitive.
  Extra declared columns are ignored.
  Symbols must match :ref:`type <kw_nesk_type>` in training or ``nesk.txt`` in prediction.
* ``pbc="T T T"`` is the default.
  All three directions must be periodic. Each flag accepts ``T``, ``true`` or ``1``, ignoring case.
  Include vacuum for layers and wires.

K-points and bands
^^^^^^^^^^^^^^^^^^

* ``nkpoints=K`` gives the positive number of k-points.
  ``kpoints="kx_0 ky_0 kz_0 kx_1 ky_1 kz_1 ..."`` contains :math:`3K` fractional coordinates in the reciprocal basis defined by :math:`\boldsymbol{a}_i\cdot\boldsymbol{b}_j=2\pi\delta_{ij}`.
* ``nbands=M`` gives the positive number of reference bands per k-point.
  ``bands="E00 E01 ... E10 E11 ..."`` contains :math:`KM` energies in eV.
  List all :math:`M` energies in ascending order for each k-point in sequence.
  Use a common energy reference across structures.

Training requires both ``nbands`` and ``bands``.
For :ref:`prediction <kw_nesk_prediction>`, either supply both in every structure or omit both throughout.
See :ref:`band_range <kw_nesk_band_range>` for the selection rules.

Minimal format example
----------------------

For the following ``nesk.in``::

  type 1 Si
  band_range 0 1

a complete one-structure ``train.xyz`` is::

  1
  Lattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 nkpoints=1 kpoints="0 0 0" nbands=1 bands="-3"
  Si 0 0 0

Use calculated energies for training. To predict without references, omit ``nbands`` and ``bands`` from the header.
