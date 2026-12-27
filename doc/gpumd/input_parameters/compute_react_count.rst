.. _kw_compute_react_count:
.. index::
   single: compute_react_count (keyword in run.in)

:attr:`compute_react_count`
===========================

Count molecules by formula, bonds by element pair and atoms by coordination number.
Optionally track reactions between sampled frames.
Bonds are inferred from distances, so this analysis works with any potential.

Syntax
------

::

  compute_react_count <interval> <output_base> [keyword value ...]

Parameters
----------

Sample every ``interval`` MD steps (positive integer).
Use one command per run and give a filename prefix ``output_base`` in an existing directory.

Bond selection
^^^^^^^^^^^^^^

Atoms :math:`i` and :math:`j` are candidates if their minimum-image distance satisfies

.. math::

   d_{ij} < R_{ij} = \tfrac{1}{2}(r_i+r_j)\,\eta.

* ``cutoff`` sets the positive scale factor :math:`\eta` (default ``1.2``).
* ``max_neigh`` limits each atom's list to the nearest candidates ranked by :math:`d_{ij}/R_{ij}` (default ``10``).
  Atom index breaks ties.
* ``perception reax`` (default) visits atoms in index order and accepts candidates in ranked order while both atoms have free valence.
  Keep atom order fixed when comparing runs, since earlier bonds can change later choices.
* ``perception mutual`` lets each atom select up to its valence from its list.
  A bond requires both atoms to select each other.

Element settings
^^^^^^^^^^^^^^^^

* ``element C,H,O``, for example, maps three atom types to elements in type order.
  The default uses the simulation's element symbols, including types initially absent.
  Types mapped to the same element contribute to the same counts.
  Use chemical symbols or ``X`` for an undefined element.
* ``radius E:r`` sets the nonnegative radius :math:`r` in Å for element ``E``.
  Zero excludes that element from the analysis.
  If all radii are zero, GPUMD skips the analysis and leaves existing files untouched.
* ``valence E:v`` sets the maximum number of bonds (nonnegative integer).
  ``valence *:v`` sets a common value, with individual overrides taking precedence.
* ``order`` sets the element order in formulas (default ``C,H,N,O``).
  Remaining elements follow in alphabetical order.

Repeat ``radius`` or ``valence`` or supply comma-separated entries without spaces, as in ``radius Sc:1.8,Ti:1.9``.
Use only elements in the type mapping.
For elements missing from the ReaxTools defaults below, specify a radius and, if positive, a valence.
A positive radius for ``X`` also requires a valence.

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

Reaction events
^^^^^^^^^^^^^^^

* ``events yes`` reports changes in molecular formula between successive sampled frames.
* ``require_balance yes`` enables events and reports only those conserving the count of each element.

Both options default to ``no``.
The first sample of each run provides the reference for the next sample.
Molecules from consecutive frames that share atoms form connected sets.
A set produces an event if any atom changes its molecular formula or enters or leaves the analysis through a type change.
Isomers share one formula, so a change in connectivity alone can go undetected.

.. _react_count_out:

Output
------

Each filename starts with ``output_base``.
Rows are appended with a ``#`` header only for an empty file.
Use distinct prefixes to separate runs, since step numbers and event IDs restart in each run.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Suffix
     - Columns
   * - ``.species.out``
     - ``step formula count``
   * - ``.bond.out``
     - ``step pair count``
   * - ``.coord.out``
     - ``step element coordination count``
   * - ``.events.out`` (optional)
     - ``step event_id n_reactants n_products reactants products balanced atom_conserved``

Only nonzero species and bond counts appear.
Pair names put the alphabetically later symbol first, as in ``O-H`` and ``H-C``.
Coordination bins include zeros from coordination 0 through the element's valence, capped at :math:`\max(1,N-1)` for :math:`N` atoms.

Events list molecules with repetitions, as in ``C2H6O+O2+O2``.
A dash (``-``) marks an empty side.
``balanced`` and ``atom_conserved`` are 1 for equal element counts and equal total numbers of analyzed atoms, respectively, and 0 otherwise.

Examples
--------

Sample every ten steps and record events for a system with atom types C, H and O::

  compute_react_count 10 combustion element C,H,O events yes

Notes
-----

* Use a fixed set of atoms and at most 32 atom types.
  Path-integral runs use centroid positions.
* Each periodic box thickness must exceed twice the largest bond cutoff.
  In skewed cells, the minimum image is taken componentwise in fractional coordinates.
* For large systems, increase ``interval`` to reduce analysis time.
  Large valences and event tracking in highly fragmented systems can require substantial memory.
