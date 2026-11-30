.. _kw_compute_react_count:
.. index::
   single: compute_react_count (keyword in run.in)

:attr:`compute_react_count`
===========================

This keyword computes distance-based transient-bond statistics for a
variable-topology simulation:

* species counts, grouped by chemical formula;
* bond counts, grouped by element pair;
* coordination-number distributions;
* optional reaction events, balanced at the formula level.

The analysis is performed on the host at the requested interval.  With a
periodic cell list the cost is linear in the number of atoms plus the number
of transient bonds; no extra CUDA kernel and no MPI communication are
involved.  A non-periodic direction uses a single cell in that direction, and a fully
non-periodic system or a slab can therefore approach O(N^2) distance checks;
increase the interval (or use a periodic box) for large non-periodic systems.  The action is usable with any GPUMD
potential, including NEP models trained for reactive systems.

Syntax
------

::

  compute_react_count <interval> <output_base> [keyword value ...]

``interval`` is a positive integer.  The analysis is performed every
``interval`` MD steps.  ``output_base`` is a path prefix.  Three files are always created; a fourth file, ``.events.out``, is
created only with ``events yes``:

::

  <output_base>.species.out
  <output_base>.bond.out
  <output_base>.coord.out
  <output_base>.events.out

The output files are appended when a new run uses an existing prefix.  A
header beginning with a hash is written only when a file is created.  Because
step numbering and event IDs restart per run, reusing a prefix places another
run rows after the previous rows; use distinct prefixes for independent runs.
Remove the files first if a single fresh output set is wanted.  Their columns are:

.. list-table::
   :header-rows: 1

   * - file
     - columns
   * - ``.species.out``
     - ``step formula count``
   * - ``.bond.out``
     - ``step pair count``
   * - ``.coord.out``
     - ``step element coordination count``
   * - ``.events.out``
     - ``step event_id n_reactants n_products reactants products balanced atom_conserved``

Bond labels use the lexicographically larger element first, for
example ``O-H`` and ``H-C``.  This is the ReaxTools convention; it is not atomic-mass
ordering.

Bond perception
---------------

For atoms :math:`i` and :math:`j` with covalent radii :math:`r_i` and
:math:`r_j`, a transient bond exists when

.. math::

   d_{ij} < \frac{1}{2}(r_i+r_j)\,\eta,

where :math:`\eta` is ``cutoff`` (default 1.2).  The comparison is strict and
is performed with the same float rounding as ReaxTools: coordinates are
converted to single precision, the minimum-image displacement is accumulated
in double precision, and the squared distance is stored as a float.

Atoms are visited in ascending atom index (which is also the GPUMD atom order
and therefore the ReaxTools atom-ID order).  Candidates are sorted by the
normalized squared distance

.. math::

   \tilde d_{ij}^2 = \frac{d_{ij}^2}{r_{ij}^2},

where the bond radius is half the sum of the two covalent radii times the
cutoff; ties are broken by atom index.  Each atom accepts its nearest
candidates first, subject to its valence.  A candidate is rejected when the
other atom is already saturated; this one-sided greedy rule follows
ReaxTools.  ``max_neigh`` limits the candidate list before the greedy
step.  ReaxTools can truncate neighbors in cell traversal order, whereas
this action retains candidates by normalized distance and breaks ties by
atom index.  Crowded environments and equal-distance candidates can therefore
produce different bonds.  Byte-for-byte agreement is not guaranteed; compare
species, bond, coordination and reaction statistics for the system of interest.

With ``perception mutual``, every atom first selects its nearest candidates
and a bond is accepted only when both atoms select each other.  This mode is
symmetric; when valence capacity is saturated, conflicts are resolved
in ascending atom-index order, so it is not strictly rank-invariant in
that limit.  The two modes can produce different statistics; ``perception
reax`` uses the ReaxTools-style greedy rule.

Species are identified by formula, for example ``C2H4O2``.  No SMILES, ring
perception or reaction graph is constructed.

Reaction events
---------------

When ``events yes`` is given, each molecule is represented by a 64-bit hash
of its atom indices and by its formula.  Between two analysis frames, atoms
whose molecule hash changes are collected, the old and new molecule hashes are
joined with a union-find, and each connected component is reported as one
event.  The reactant and product sides are written as formula multisets, for
example ``C2H6O+O2+O2``.  ``balanced`` compares the element counts and
``atom_conserved`` compares the total number of atoms; both are written as
``0`` or ``1``.

The first analysis frame only initializes the previous-frame state; no events
are emitted for it.  Events are emitted immediately; there is no ``stable``
delay.  Event numbering and the reference state are reset for each run.

Default element table
--------------------

Radii are in Angstrom and are used as the covalent radii above.  Elements
not in the table have radius 0 (no bonds) and valence 4.
If all configured element radii are zero, the action prints a warning once
and skips all reaction analysis for that run.  It creates no output files
and leaves existing output files untouched.  No positions or types are
copied from the GPU for this disabled action.

========  ======  =======
Element   radius  valence
========  ======  =======
H          1.05        1
He         1.40        0
Li         1.82        1
Be         2.00        2
B          2.00        3
C          1.70        4
N          1.55        4
O          1.70        2
F          1.35        1
Ne         1.54        0
Na         1.36        1
Mg         1.18        2
Al         2.00        3
Si         2.10        4
P          1.80        6
S          1.80        6
Cl         2.27        7
Ar         1.88        0
K          1.76        1
Ca         1.37        2
Fe         2.00        6
Co         2.00        3
Ni         1.63        2
Cu         1.90        2
Zn         1.39        2
Br         1.85        7
I          1.98        7
========  ======  =======

Keywords
--------

``cutoff <real>``
   Distance prefactor :math:`\eta`.  Default: ``1.2``.

``element <s1,s2,...>``
   Comma-separated element symbols, in GPUMD type order.  If omitted, the
   complete active NEP species mapping is used when available; otherwise
   symbols are inferred from the atoms in ``model.xyz``.  The active mapping
   includes initially absent species requested by semi-grand MC.  If a type
   cannot be identified, a complete explicit list is required.  Multiple
   types may map to the same element; all statistics aggregate by element.

``radius <E:r>``
   Override the covalent radius of element ``E`` in Angstrom.  May be repeated.
   Unknown elements have radius 0 and cannot form bonds.

``valence <E:v>``
   Override the maximum valence of element ``E``.  May be repeated.
   ``valence *:0`` applies the value to every element and takes precedence
   over individual E:v entries; when 0, all coordination rows collapse to 0.

``max_neigh <int>``
   Maximum number of nearest candidates considered per atom.  Default: ``10``.

``order <s1,s2,...>``
   Formula element order.  Default: ``C,H,N,O``.  Elements not listed are
   appended in alphabetical order.

``events <yes|no>``
   Write the reaction-event output file.  Default: ``no``.

``require_balance <yes|no>``
   If ``yes``, events whose element counts do not balance are not written.
   Implies ``events yes``.  Default: ``no``.

``perception <reax|mutual>``
   Bond-perception rule.  Default: ``reax``.


Example
-------

::

  compute_react_count 10 react/combustion cutoff 1.2 element C,H,O order C,H,O events yes

This analyzes every 10 MD steps and writes ``react/combustion.species.out``,
``react/combustion.bond.out``, ``react/combustion.coord.out`` and
``react/combustion.events.out``.

Restrictions
------------

* Each periodic direction must be at least twice the largest bond radius
  (half the pair cutoff); thinner boxes are rejected because a single
  minimum-image bond per atom pair would miss periodic images.  If the box
  is only slightly thicker than this minimum, the cell grid can have one bin
  in that direction, so that direction is analyzed without a cell-list
  speedup.
* The periodic cell grid is capped at four million cells; larger grids are
  rejected instead of allocating unbounded memory.
* Not intended for path-integral MD; the centroid position is used.
* Every atom must be present in every analysis frame.  Atom insertion or
  deletion is not modelled.
* The action is host-side.  For very large systems, increase ``interval`` to
  amortize the position/type copies.
