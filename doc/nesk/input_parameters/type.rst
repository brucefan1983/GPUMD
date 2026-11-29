.. _kw_nesk_type:
.. index::
   single: type (keyword in nesk.in)

``type``
========

This keyword specifies the chemical species in the NeSK model.

Syntax
------

::

  type <number_of_types> <symbol_1> <symbol_2> ...

Parameters
----------

``<number_of_types>`` is a positive integer and must equal the number of following symbols.
The symbols must be distinct and match the species in :ref:`train.xyz and test.xyz <nesk_train_test_xyz>`.
The order fixes the type indices used by the model.

Default
-------

This keyword is required and must occur exactly once.

Examples
--------

::

  type 2 Si Ge

Notes
-----

Use the same species order when loading :ref:`nesk.txt <nesk_txt>` for prediction.
