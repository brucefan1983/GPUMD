.. _nesk_in:
.. index::
   single: nesk.in (input file)

``nesk.in``
===========

Select training or prediction and the :ref:`model settings <nesk_input_parameters>`.

File format
-----------

Write one keyword per line. Blank lines and text following ``#`` are ignored.
Keywords and element symbols are case-sensitive.

* Training requires :ref:`type <kw_nesk_type>` exactly once. Other keywords have defaults.
* :ref:`Prediction <kw_nesk_prediction>` accepts only ``prediction 1`` and an optional :ref:`band_range <kw_nesk_band_range>`.
  The model settings come from :ref:`nesk.txt <nesk_txt>`.

Example
-------

Train Si with the default ``sp3`` basis and six reference bands starting at index 4::

  type 1 Si
  band_range 4 10

Each training structure must contain at least two Si atoms and supply at least ten reference bands per k-point.
To evaluate the same range with this model, use::

  prediction 1
  band_range 4 10
