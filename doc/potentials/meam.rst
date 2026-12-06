.. _meam_potential:
.. index::
   single: Modified embedded-atom method

Modified embedded-atom method
=============================

:program:`GPUMD` supports the modified embedded-atom method (MEAM) [Baskes1992]_
and its second-nearest-neighbor extension (2NN-MEAM) [Lee2000]_ in CUDA and HIP builds.
Both forms support systems with multiple atom types.

Potential form
--------------

The site potential energy is

.. math::

   U_i = F_i(\bar{\rho}_i) + \frac{1}{2} \sum_{j \neq i} S_{ij} \phi_{ij}(r_{ij}).

Here, :math:`F_i` is the embedding function for the type of atom :math:`i`,
and :math:`\bar{\rho}_i` is the local electron density divided by the reference background density.
The local electron density combines radial and angular contributions from neighboring atoms.
The pair potential :math:`\phi_{ij}` depends on the types of atoms :math:`i` and :math:`j`
and their separation :math:`r_{ij}`.
The factor :math:`S_{ij}` includes screening by surrounding atoms and the radial cutoff function.
:program:`GPUMD` computes analytic forces and all nine components of the per-atom virial.

File format
-----------

The potential file is a descriptor that names the elemental library and an optional parameter override file.
Both parameter files use the `LAMMPS pair_style meam <https://docs.lammps.org/pair_meam.html>`_ format
with energies in eV and distances in Å.

The potential file reads::

   meam <num_types> <list of elements>
   <library file>
   <override file or NULL>

Here, ``num_types`` is the number of atom types, followed by that many distinct element names.
The order of the elements must match the order used to index the override file.
Use ``NULL`` on the third line to use the library and default settings without an override file.

Set the radial cutoff with ``rc`` in the override file. The default is 4 Å.
To select 2NN-MEAM for the element pair :math:`I,J`, set ``nn2(I,J) = 1`` in the override file.
The indices :math:`I` and :math:`J` start at 1 and follow the order in the first line of the descriptor.
A zero or omitted ``nn2`` setting selects the original formulation for that pair.

Relative paths to the library and override files are resolved from the descriptor's directory.
Quote a path that starts with ``#`` or contains whitespace followed by ``#``.
In an unquoted path, whitespace followed by ``#`` starts an inline comment.
A ``#`` within an unquoted filename is allowed when it does not start a comment.

To select alternate library entries, add an optional fourth line::

   library_elements <list of library entry names>

List one library entry name for each element in the order given on the first line.
By default, the element names are used to look up the library entries.

For example, if the override file uses indices 1 and 2 for Ga and In, respectively,
the descriptor ``meam.txt`` reads::

   meam 2 Ga In
   library.meam
   GaIn.meam

Use the :ref:`potential command <kw_potential>` in ``run.in`` to load the descriptor::

   potential meam.txt

For a single-element descriptor with the header ``meam 1 Ni``,
the optional line ``library_elements Ni4`` selects the ``Ni4`` library entry for Ni.

Notes
-----

The ``meam`` selector supports standard MEAM and 2NN-MEAM with up to 32 atom types.

Atoms beyond the radial pair cutoff can contribute to screening.
In each periodic direction :math:`i`, the perpendicular box thickness :math:`h_i` must satisfy

.. math::

   h_i > 2.5 (R_{\mathrm{screen}} + r_{\mathrm{skin}}).

Here, :math:`R_{\mathrm{screen}}` is the screening search radius derived from the potential parameters,
and :math:`r_{\mathrm{skin}}` is the skin distance of the shared candidate neighbor list (1 Å).
:program:`GPUMD` checks the current box at every force evaluation, including during deformation.
Replicate smaller periodic cells before use.
