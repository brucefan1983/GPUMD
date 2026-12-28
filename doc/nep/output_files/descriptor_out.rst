.. _descriptor_out:
.. index::
   single: descriptor.out (output file)

``descriptor.out``
==================

In :ref:`prediction mode <kw_prediction>` for energy models, :ref:`output_descriptor <kw_output_descriptor>` appends normalized descriptors in ``train.xyz`` order.
Rename or remove the file before running to keep only new results.

File format
-----------

Mode 1 writes one row per structure, averaging over its atoms.
Mode 2 writes one row per atom.
Each column represents a descriptor component.
See :ref:`l_max <nep_model_dimensions>` for the structural count and :ref:`spin_version <nep_spin_dimensions>` for the magnetic count.

The structural components start with radial descriptors followed by three-body angular descriptors.
The remaining invariant blocks follow the switch order in :ref:`l_max <kw_l_max>`:
``q222``, ``q1111``, ``q112``, ``q123``, ``q233``, and ``q134``, omitting disabled blocks.
Within each angular block, the radial index increases from 0 to :math:`n_\mathrm{max}^\mathrm{A}`.

For ``nep_temperature``, the last column is the electronic temperature in kelvin divided by 1000.
For NEP-spin, magnetic components follow the structural components.
