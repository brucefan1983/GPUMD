.. _kw_output_descriptor:
.. index::
   single: output_descriptor (keyword in nep.in)

``output_descriptor``
=========================

Select per-structure or per-atom descriptor output in prediction mode.

Syntax
------

::

  output_descriptor <mode>

Parameters
----------

Use ``0`` to disable output (default), ``1`` for structure averages or ``2`` for individual atoms.

Output
------

With :ref:`prediction 1 <kw_prediction>`, modes 1 and 2 append normalized descriptors to :ref:`descriptor.out <descriptor_out>`.

Examples
--------

::

  prediction 1
  output_descriptor 1

Notes
-----

Descriptor output is not available for ``model nep_dipole`` or ``model nep_polarizability``.
