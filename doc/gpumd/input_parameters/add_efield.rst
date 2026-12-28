.. _kw_add_efield:
.. index::
   single: add_efield (keyword in run.in)

``add_efield``
==================

Apply a constant or periodically varying electric field to an atom group.

Syntax
------

::

  add_efield <group_method> <group_id> <Ex> <Ey> <Ez> [mode]
  add_efield <group_method> <group_id> <file> [mode]

Parameters
----------

* Select a :ref:`group <grouping_methods>` and give Cartesian field components in V/Å.
* For a periodic field, give the number of vectors :math:`N\geq2` on the first line of ``file`` and one ``Ex Ey Ez`` triplet on each of the next ``N`` lines.
  GPUMD uses vector 0 initially and vector :math:`n\bmod N` after step :math:`n`.
* ``bec`` (default for qNEP) contracts the electric field with the predicted :term:`BEC` tensor. This mode requires qNEP.
* ``charge`` multiplies the field by the predicted qNEP charge or by ``charge:R:1`` from :ref:`model.xyz <model_xyz>` for other models. It is the default for those models.

Output
------

None.

Examples
--------

Apply 0.1 V/Å along x to group 1 of grouping method 2::

  add_efield 2 1 0.1 0 0

Use charges with a periodic field::

  add_efield 0 2 field.txt charge

For example, ``field.txt`` can cycle through the three axes::

  3
  0.10 0.00 0.00
  0.00 0.10 0.00
  0.00 0.00 0.10

Notes
-----

You can apply multiple fields in one run.
