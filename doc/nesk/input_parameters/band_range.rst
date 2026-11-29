.. _kw_nesk_band_range:
.. index::
   single: band_range (keyword in nesk.in)

``band_range``
==============

This keyword selects the reference bands used for training and comparison.

Syntax
------

::

  band_range <min> <max>

Parameters
----------

Indices are zero-based and the upper endpoint is excluded: :math:`0\leq\mathrm{min}<\mathrm{max}`.
Let :math:`B=\mathrm{max}-\mathrm{min}`.
The lowest :math:`B` NeSK eigenvalues, ordered by energy at each k-point, are matched to reference bands :math:`\mathrm{min},\ldots,\mathrm{max}-1`.
Thus, NeSK band 0 is compared with reference band ``<min>``.

For each structure, :math:`B` must not exceed the number of atoms multiplied by the number of orbitals per atom.
When reference bands are provided, ``<max>`` must not exceed ``nbands`` in the XYZ header.

Default
-------

``band_range 0 6``

Examples
--------

::

  band_range 4 10

Notes
-----

The example fits the six lowest NeSK bands to reference bands 4 through 9.
Use :ref:`band_weight <kw_nesk_band_weight>` to weight bands within this window.
The output column labels are documented under :ref:`band_train.out <nesk_band_out>`.
