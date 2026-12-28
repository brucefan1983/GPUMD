.. _kw_output_descriptor:
.. index::
   single: output_descriptor (keyword in nep.in)

``output_descriptor``
=========================

Output normalized descriptors for energy models in :ref:`prediction mode <kw_prediction>`.

Syntax
------

::

  output_descriptor <mode>

Parameters
----------

Use ``0`` to disable output (default), ``1`` for structure averages or ``2`` for individual atoms.

Output
------

Modes 1 and 2 append to :ref:`descriptor.out <descriptor_out>`.

Examples
--------

::

  prediction 1
  output_descriptor 1

Notes
-----

None.
