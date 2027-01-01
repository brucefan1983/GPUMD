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

.. _nesk_in_example:

Example
-------

Train Si on the lowest band in the :ref:`train.xyz example <nesk_train_xyz>` using the default ``sp3`` basis::

  type 1 Si
  band_range 0 1

For :ref:`prediction <kw_nesk_prediction>` over the same range, use::

  prediction 1
  band_range 0 1
