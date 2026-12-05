.. _kw_compute_cna:
.. index::
   single: compute_cna (keyword in run.in)

``compute_cna``
===============

This keyword counts atoms in each local structure class on the fly using Common Neighbor Analysis (CNA).
It supports adaptive CNA (a-CNA), which computes local bond cutoffs from the neighbor distances, and conventional fixed-cutoff CNA.
It works for both classical :term:`MD` (including hybrid :term:`MC`/:term:`MD`) and :term:`PIMD`.

Syntax
------

This keyword has two forms::

  compute_cna <interval> adaptive [rc_max <value>] [diamond] [group <grouping_method> <group_id>]
  compute_cna <interval> cutoff <rc> [group <grouping_method> <group_id>]

Parameters
----------

* :attr:`interval` is the sampling interval in :term:`MD` steps. It must be a positive integer not exceeding the number of steps in the current :ref:`run <kw_run>`.
* :attr:`adaptive` selects adaptive CNA (Stukowski, 2012), which scales local bond cutoffs automatically from each atom's sorted nearest-neighbor distances.

  * :attr:`rc_max` *(optional)* sets the radius :math:`r_{\mathrm{max}}` (in Ångstrom, default ``6.0``) within which nearest neighbors are searched.
    The ``FCC``, ``HCP``, and ``ICO`` tests require at least 12 neighbors within :math:`r_{\mathrm{max}}` of the center atom, and the ``BCC`` test requires at least 14; choose :math:`r_{\mathrm{max}}` larger than the lattice constant to identify ``BCC``.
    The ``diamond`` test requires the 4 nearest neighbors of the center atom and of each of these neighbors within :math:`r_{\mathrm{max}}`; the reconstructed second-neighbor shell may extend beyond :math:`r_{\mathrm{max}}`.
  * :attr:`diamond` *(optional)* enables extended second-nearest-neighbor diamond structure identification (Maras et al., 2016) to classify four-coordinated ``CUBIC_DIAMOND`` and ``HEX_DIAMOND`` environments in addition to close-packed and ``BCC`` structures.

* :attr:`cutoff` selects conventional fixed-cutoff CNA (Faken & Jónsson, 1994) using a positive radial cutoff :attr:`rc` (in Ångstrom).
* :attr:`group` *(optional)* restricts structure counting to center atoms belonging to :attr:`group_id` of :attr:`grouping_method`, while retaining all atoms in the simulation box as candidate neighbors so local coordination shells at group boundaries remain intact.

In every periodic direction, the simulation box thickness must be greater than twice the radial search cutoff (:math:`2\,r_{\mathrm{max}}` in :attr:`adaptive` mode or :math:`2\,r_c` in :attr:`cutoff` mode; small boxes with thickness :math:`\le 2` cutoffs are rejected).
The radial search cutoff also sets the cell width for neighbor searching. A cutoff that is too small relative to the box can require more cells than GPUMD can index, or more than the larger of :math:`2^{24}` cells and 64 cells per atom. If the cell grid is rejected for this reason, increase :attr:`rc_max` or :attr:`rc`, as appropriate for the analysis.
Specify ``compute_cna`` before each :ref:`run <kw_run>` that should produce output.
For path-integral runs (:term:`PIMD`, :term:`RPMD`, and :term:`TRPMD`), the calculation uses the positions of bead 0, following :ref:`compute_rdf <kw_compute_rdf>`.

Output
------

The structure counts are written to the :ref:`cna.out <cna_out>` file.

Examples
--------

Example 1: Track ``FCC``, ``HCP``, ``BCC``, and ``ICO`` phase counts every 100 steps using adaptive CNA::

   compute_cna 100 adaptive

Example 2: Track cubic and hexagonal diamond polytypes (e.g., in C, Si, Ge, SiC, or GaN) alongside close-packed and ``BCC`` phases::

   compute_cna 50 adaptive diamond

Example 3: Conventional fixed-cutoff CNA for FCC Cu (:math:`a_0 = 3.615` Å, :math:`r_c \approx 0.854\,a_0 = 3.09` Å) restricted to group 1 of grouping method 0::

   compute_cna 100 cutoff 3.09 group 0 1

Notes
-----

Method
^^^^^^

For each center atom :math:`i` and each neighbor :math:`u` in its local coordination shell, CNA characterizes the pair :math:`(i, u)` by the integer triplet :math:`(n_{\mathrm{cn}}, n_{\mathrm{bonds}}, l_{\mathrm{max}})`:

* :math:`n_{\mathrm{cn}}`: number of common neighbors shared by :math:`i` and :math:`u`;
* :math:`n_{\mathrm{bonds}}`: number of bonds among those :math:`n_{\mathrm{cn}}` common neighbors;
* :math:`l_{\mathrm{max}}`: number of bonds in the largest connected set of bonds among the common neighbors.

This definition of :math:`l_{\mathrm{max}}` follows the adaptive CNA of Stukowski (2012).
It requires the bonds of the :math:`(4, 4, 4)`, :math:`(5, 5, 5)`, and :math:`(6, 6, 6)` signatures to be connected, whereas criteria based only on the numbers of bonds per common neighbor do not.

Atoms are classified from their local bond signatures as follows:

* ``FCC``: 12 neighbors with all 12 bonds having signature :math:`(4, 2, 1)`;
* ``HCP``: 12 neighbors with 6 bonds of :math:`(4, 2, 1)` and 6 bonds of :math:`(4, 2, 2)`;
* ``ICO``: 12 neighbors with all 12 bonds having signature :math:`(5, 5, 5)`;
* ``BCC``: 14 neighbors with 8 bonds of :math:`(6, 6, 6)` and 6 bonds of :math:`(4, 4, 4)`;
* ``OTHER``: any atom not matching the above crystalline signatures (e.g., liquid, amorphous, free surface, grain boundary, or dislocation core).

In :attr:`adaptive` mode, neighbors are ordered by squared distance, with atom index used to break exact ties.
The local bond cutoff for testing 12-coordinated structures is scaled per atom from the sorted nearest-neighbor distances :math:`r_{(1)} \le \dots \le r_{(12)}` as

.. math::

   r_{\mathrm{cut}}^{\mathrm{12}} = \frac{1 + \sqrt{2}}{2} \left( \frac{1}{12} \sum_{m=1}^{12} r_{(m)} \right),

and for 14-coordinated ``BCC`` structures from :math:`r_{(1)} \le \dots \le r_{(14)}` as

.. math::

   r_{\mathrm{cut}}^{\mathrm{bcc}} = \frac{1 + \sqrt{2}}{2} \left[ \frac{1}{14} \left( \sum_{m=1}^{8} \frac{r_{(m)}}{\sqrt{3}/2} + \sum_{m=9}^{14} r_{(m)} \right) \right].

When :attr:`diamond` is enabled in :attr:`adaptive` mode, for each atom whose 4 nearest neighbors mutually include it among their own 4 nearest neighbors, the 12 second-nearest neighbors are assembled by vector addition and tested with the 12-neighbor adaptive CNA criterion above, classifying ``FCC``-like second-neighbor cages as ``CUBIC_DIAMOND`` and ``HCP``-like cages as ``HEX_DIAMOND``.
These labels describe the local coordination of individual atoms.
The diamond test is applied first, and atoms that it does not classify are tested with adaptive CNA.
Only atoms with a complete diamond second-neighbor shell are counted as ``CUBIC_DIAMOND`` or ``HEX_DIAMOND``.
Separate labels for the first and second neighbors of diamond atoms, as provided by some analysis tools, are not used; such atoms are counted by the adaptive CNA result, usually ``OTHER``.
