.. _nesk_band_out:
.. index::
   single: band_train.out (output file)

``band_train.out``
==================

This file contains the predicted bands for all structures and k-points in ``train.xyz``.
Reference bands are included when supplied. The file is written after training or prediction.

File format
-----------

The header gives reference-band indices and weights, followed by the column names.
For example, ``band_range 4 10`` with unit weights gives::

  # band_weights 4:1 5:1 6:1 7:1 8:1 9:1
  # structure kpoint kx ky kz nesk_0 nesk_1 nesk_2 nesk_3 nesk_4 nesk_5 ref_4 ref_5 ref_6 ref_7 ref_8 ref_9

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
The output includes the full selected band range, regardless of band weights.
