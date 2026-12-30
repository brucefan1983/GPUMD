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

.. _descriptor_out:
.. index::
   single: descriptor.out (output file)

Output
------

Modes 1 and 2 append normalized descriptors to ``descriptor.out`` in :ref:`train.xyz <train_test_xyz>` order, with one column per component.
See :ref:`l_max <nep_model_dimensions>` for the structural count and :ref:`spin_version <nep_spin_dimensions>` for the magnetic count.

The structural components start with radial descriptors followed by three-body angular descriptors.
The remaining invariant blocks follow the switch order in :ref:`l_max <kw_l_max>`:
``q222``, ``q1111``, ``q112``, ``q123``, ``q233``, and ``q134``, omitting disabled blocks.
Within each angular block, the radial index increases from 0 to :math:`n_\mathrm{max}^\mathrm{A}`.

For ``nep_temperature``, the last column is the electronic temperature in kelvin divided by 1000.
For NEP-spin, magnetic components follow the structural components.

Examples
--------

::

  prediction 1
  output_descriptor 1

Notes
-----

None.
