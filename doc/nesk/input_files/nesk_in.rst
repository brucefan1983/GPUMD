.. _nesk_in:
.. index::
   single: nesk.in (input file)

``nesk.in``
===========

Select training or prediction and the :ref:`model settings <nesk_input_parameters>`.

File format
-----------

Write one keyword per line. Blank lines are ignored. Leave a space before ``#`` for an inline comment.
Keywords and element symbols are case-sensitive.
For training, specify :ref:`type <kw_nesk_type>` exactly once. Other keywords have defaults.

Example
-------

Train Si with the default ``sp3`` basis and six reference bands starting at index 4::

  type 1 Si
  band_range 4 10

Each training structure must contain at least two Si atoms and supply at least ten reference bands per k-point.
For :ref:`prediction <kw_nesk_prediction>` over the same range, use::

  prediction 1
  band_range 4 10
