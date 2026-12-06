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

The analysis is performed on the host at the requested interval.  A periodic
cell list limits distance checks to nearby cells in ordinary bounded-density
systems; highly occupied cells can still require O(N^2) candidate checks.
``max_neigh`` limits retained candidates after this search.  A non-periodic
direction uses a single cell, so fully non-periodic systems and slabs can also
approach O(N^2) distance checks.  Increase the interval for large systems with
many candidates.  No extra CUDA kernel or MPI communication is involved.  The
action is usable with any GPUMD potential, including NEP models trained for
reactive systems.
Host memory also grows with the number of analyzed molecules.  With
``events yes``, previous and current formula/composition records are retained;
highly fragmented, large systems can require substantial additional host RAM.
The per-atom bond table reserves up to ``N * maxbond`` entries.  ``maxbond`` is
at least 1 and otherwise the largest active valence capped by ``N - 1``;
unusually large valence settings can therefore increase host memory sharply.

Syntax
------

::

  compute_react_count <interval> <output_base> [keyword value ...]

``interval`` is a positive integer.  The analysis is performed every
``interval`` MD steps.  ``output_base`` is a path prefix; its parent directory
must already exist.  If at least one configured radius is positive, three files
are created; a fourth file,
``.events.out``, is created when event output is enabled with ``events yes`` or
``require_balance yes``:

::

  <output_base>.species.out
  <output_base>.bond.out
  <output_base>.coord.out
  <output_base>.events.out

The output files are appended when a new run uses an existing prefix.  A
header beginning with a hash is written when an output file is empty.  Because
step numbering and event IDs restart per run, reusing a prefix places another
run rows after the previous rows; use distinct prefixes for independent runs.
GPUMD permits at most one ``compute_react_count`` action per run.  A later run
may configure the action again and reuse the prefix to append another set of
rows.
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

Species rows are written only for formulas present in that frame, and bond rows
only for element pairs with at least one bond.  Coordination rows include every
active element/coordination bin through its configured valence capped at
``max(1, N - 1)``, including bins with a count of zero.

Bond labels use the lexicographically larger element first, for
example ``O-H`` and ``H-C``.  This is the ReaxTools convention; it is not atomic-mass
ordering.

Bond perception
---------------

For atoms :math:`i` and :math:`j` with atom bond-perception radii
:math:`r_i` and :math:`r_j`, a transient bond exists when

.. math::

   d_{ij} < \frac{1}{2}(r_i+r_j)\,\eta,

where :math:`\eta` is the global effective bond-perception parameter ``cutoff``
(default 1.2).  The atom bond-perception radii are reference radii used by this
distance criterion.  The parameters and defaults follow the ReaxTools
distance-perception convention.  The comparison is strict and
uses GPUMD's double-precision coordinates and box matrix.  Each atom's periodic
fractional coordinates are wrapped to ``[0, 1)`` before the displacement is
reduced using GPUMD's component-wise fractional minimum-image convention.  This keeps
the result invariant under arbitrary integer lattice translations within the
fractional precision retained by the stored coordinates.  Highly skewed cells
follow this GPUMD convention; other lattice images are not enumerated for a
closest-vector search.  The squared distance and bond threshold are compared in
single precision; configurations whose squared bond threshold underflows to
zero or overflows are rejected.  Coordinates are not converted to single
precision before the displacement is calculated.

Atoms are visited in ascending atom index (which is also the GPUMD atom order
and therefore the ReaxTools atom-ID order).  Candidates are sorted by the
normalized squared distance

.. math::

   \tilde d_{ij}^2 = \frac{d_{ij}^2}{r_{ij}^2},

where :math:`r_{ij}` is half the sum of the two atom bond-perception radii
multiplied by the global effective bond-perception parameter.  Ties are broken
by atom index.  Each atom accepts its nearest
candidates first, subject to its valence.  A candidate is rejected when the
other atom is already saturated; this one-sided greedy rule follows
ReaxTools.  ``max_neigh`` limits the candidate list before the greedy
step.  ReaxTools can truncate neighbors in cell traversal order, whereas
this action retains candidates by normalized distance and breaks ties by
atom index.  Crowded environments and equal-distance candidates can therefore
produce different bonds.  Byte-for-byte agreement is not guaranteed; compare
species, bond, coordination and reaction statistics for the system of interest.
Because accepted bonds consume valence as atoms are visited, reordering the
same coordinates can change the ``reax`` topology and its formula counts.  This
order sensitivity follows ReaxTools' ``build_bonds_by_radius`` traversal; keep
atom order fixed when comparing runs.

With ``perception mutual``, every atom first selects its nearest candidates
and a bond is accepted only when both atoms select each other.  This mode is
symmetric, and each atom's degree is bounded by its selected candidate count
and valence.  Equal-distance candidate ties are broken by atom index, so
reordering atoms can change selections in tied environments.  The two modes
can produce different statistics; ``perception reax`` uses the ReaxTools-style
greedy rule.

Species are grouped by formula, for example ``C2H4O2``.  This is a lite
analysis: constitutional isomers with the same formula are not distinguished,
and no SMILES, bond-order, or ring analysis is performed.

Reaction events
---------------

When event output is enabled with ``events yes`` or implied by
``require_balance yes``, each exact formula is assigned a unique run-local
integer ID.  Molecules with the same formula share the same ID, independent of
their atom indices.  Between analysis frames, atoms whose formula ID changes or
enter or leave the analyzed set are collected.  Previous and current molecules
are joined through every shared atom; components containing a changed atom form
events.  The reactant
and product sides are written as formula multisets, for example
``C2H6O+O2+O2``.  A ``-`` marks an empty event side.  ``balanced`` compares the
element counts of analyzed
molecules, and ``atom_conserved`` compares their total atom counts; both are
written as ``0`` or ``1``.

Events use formula identity.  Changes to bonds or molecular connectivity that
leave every involved molecule with the same formula are not reported as events.
Isomerization is therefore outside the scope of this analysis.

The first analysis frame only initializes the previous-frame state; no events
are emitted for it.  Events are emitted immediately; there is no ``stable``
delay.  Event numbering and the reference state are reset for each run.

Default element table
---------------------

Atom bond-perception radii are reference radii in Angstrom for the distance
criterion above.  The default radii and valences follow ReaxTools.  Element
symbols must be one of the 118 chemical elements or ``X``.  A valid element
absent from the table requires a user-provided ``radius``; a positive radius also requires
``valence``.  ``X`` is the undefined-element fallback and defaults to radius 0
and valence 0.  Giving ``X`` a positive radius requires an explicit valence or
``valence *`` value.
If all configured element radii are zero, the action prints a warning once
and skips all reaction analysis for that run.  It creates no output files
and leaves existing output files untouched.  No positions or types are
copied from the GPU for this disabled action.

When at least one element has a positive radius, an element configured with
radius 0 is excluded from bond, molecule, species, coordination, and event
components.  It can be used for a background material that should not appear in
the analyzed reaction products.  A type switch across the zero/positive-radius
boundary is tracked as entry to or exit from the analyzed set; the zero-radius
type itself is never written.  For example, an isolated ``C`` changing to a
zero-radius type produces ``C -> -``.  If positive-radius atoms remain
connected, their formulas appear on both affected sides.  ``-`` appears only
when an event side contains no analyzed molecules.

========  ======  =======
Element   radius  valence
========  ======  =======
X          0.00        0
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
   Global effective bond-perception parameter :math:`\eta`.  Default: ``1.2``.

``element <s1,s2,...>``
   Comma-separated element symbols, in GPUMD type order.  If omitted, the
   complete active NEP species mapping is used when available; otherwise
   symbols are inferred from the atoms in ``model.xyz``.  The active mapping
   includes initially absent species requested by semi-grand MC.  If a type
   cannot be identified, a complete explicit list is required.  Multiple
   types may map to the same element; all statistics aggregate by element.
   Symbols are validated against the 118 elements plus ``X``.

``radius <E:r>``
   Override the atom bond-perception radius of element ``E`` in Angstrom.
   May be repeated.
   Several overrides may also be given as a comma-separated value, for example
   ``radius Sc:1.8,Ti:1.9,V:1.7``.  This keeps long configurations within
   GPUMD's 32-token limit for each run command; do not put spaces around commas.
   ``E`` must occur in the configured type-to-element mapping.  A zero radius
   excludes that element from the analysis.  Elements without default values
   require an explicit radius.  A positive radius also requires a valence,
   either per element or through ``valence *:v``; a zero-radius element does
   not need a valence value.

``valence <E:v>``
   Override the maximum valence of element ``E``.  May be repeated.
   Several overrides may be comma-separated in one value, for example
   ``valence Sc:3,Ti:4,V:5``; spaces around commas are not allowed.
   ``E`` must occur in the configured type-to-element mapping.
   ``valence *:v`` applies the value to every configured type, including ``X``,
   as a default.  Individual ``E:v`` entries override this value regardless of
   keyword order.

``max_neigh <int>``
   Maximum number of nearest candidates considered per atom.  Default: ``10``.

``order <s1,s2,...>``
   Formula element order.  Symbols must be valid elements or ``X``.  Default:
   ``C,H,N,O``.  Elements not listed are appended in alphabetical order.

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

* Each atom pair uses GPUMD's single minimum-image displacement; periodic
  images are not enumerated separately.  Before each analysis, GPUMD's
  ``Box::is_small_box`` checks the current box against the maximum bond cutoff.
  Analysis exits with an input error if the box is too small.
* The periodic cell grid is capped at four million cells; larger grids are
  rejected instead of allocating unbounded memory.
* Not intended for path-integral MD; the centroid position is used.
* Every atom must be present in every analysis frame.  Atom insertion or
  deletion is not modelled.  ``atom_conserved`` compares the analyzed atoms
  in an event and can be zero when a type enters or leaves the analyzed set.
* The action is host-side.  For very large systems, increase ``interval`` to
  amortize the position/type copies.
* At most 32 configured atom types are supported in one run.  The element
  whitelist still recognizes all 118 elements and ``X``; the limit is on the
  number of simultaneously configured GPUMD types.
