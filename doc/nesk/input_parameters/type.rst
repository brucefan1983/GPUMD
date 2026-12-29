.. _kw_nesk_type:
.. index::
   single: type (keyword in nesk.in)

``type``
========

This keyword specifies the chemical species in the NeSK model.

Syntax
------

::

  type <number_of_types> <symbol_1> ... <symbol_N>

Parameters
----------

``<number_of_types>`` is a positive integer and must equal the number of following symbols.
The symbols must be distinct and match the species in :ref:`train.xyz <nesk_train_xyz>`.
The order fixes the type indices used by the model.

Default
-------

Required exactly once for training. Prediction reads the species from :ref:`nesk.txt <nesk_txt>`.

Examples
--------

::

  type 2 Si Ge

Notes
-----

None.
