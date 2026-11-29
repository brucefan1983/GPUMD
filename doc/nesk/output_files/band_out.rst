.. _nesk_band_out:
.. index::
   single: band_train.out (output file)
   single: band_test.out (output file)

``band_*.out``
==============

The ``band_train.out`` and ``band_test.out`` files contain the final model's predicted bands and the corresponding reference bands.
They cover all structures and k-points in ``train.xyz`` and ``test.xyz``, respectively.
``band_test.out`` is written only when a test set is supplied during training.

In :ref:`prediction mode <kw_nesk_prediction>`, the results for ``train.xyz`` are also written to ``band_train.out``.

File format
-----------

The first header line lists the selected reference-band indices and their weights.
The second header line names the data columns.
For example, with ``band_range 2 5`` and unit weights::

  # band_weights 2:1 3:1 4:1
  # structure kpoint kx ky kz nesk_0 nesk_1 nesk_2 ref_2 ref_3 ref_4

Let :math:`B` be the number of selected bands.
Each subsequent row corresponds to one k-point and contains:

1. The structure index, starting at 0 in input-file order.
2. The k-point index, starting at 0 within that structure.
3. Three fractional reciprocal coordinates, in the same convention as the input ``kpoints`` field.
4. The lowest :math:`B` predicted eigenvalues in ascending order, in eV.
5. The :math:`B` selected reference eigenvalues in eV, if reference bands were supplied.

Thus there are :math:`5+2B` columns with reference bands, or :math:`5+B` without them.
Rows follow the structure and k-point order of the input file.
The ``nesk_0`` column always denotes the lowest model eigenvalue, even when the first selected reference-band index is nonzero.
The output includes the full selected band range, regardless of :ref:`band_curriculum <kw_nesk_band_curriculum>` and band weights.
