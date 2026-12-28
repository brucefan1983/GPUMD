.. _bec_out:
.. index::
   single: bec_train.out (output file)
   single: bec_test.out (output file)

``bec_*.out``
=============

Charge models write :term:`BEC` files only when at least one :ref:`input structure <train_test_xyz>` read by ``nep`` contains ``bec`` labels.
Each atom has one row with nine predicted components followed by nine targets in units of :math:`e`.
Both tensors use the order ``xx xy xz yx yy yz zx zy zz``.
For structures without labels, the nine target zeros are placeholders. Exclude these rows when computing errors.
