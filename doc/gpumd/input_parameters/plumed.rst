.. _kw_plumed:
.. index::
   single: plumed (keyword in run.in)

``plumed``
===================

Use :ref:`PLUMED <plumed_setup>` to monitor collective variables (CVs) or bias an MD run.

Syntax
------

::

  plumed <file> <interval> <restart>
  plumed <file> 1 <restart> path_integral coordinate_mean
  plumed <file> 1 <restart> path_integral cv_mean [path_contraction <lambda>]

Parameters
----------

* ``file`` is the PLUMED input file.
* ``interval`` is a positive integer in MD steps. Use 1 for biasing. Larger intervals are for analysis only.
* ``restart`` is 0 for a new calculation or 1 to resume PLUMED, including previous biases and output files.

Output
------

PLUMED writes the files requested in its input, including any requested bias energy.

Examples
--------

To monitor a distance every 1000 steps, add this line before ``run``::

  plumed plumed.dat 1000 0

Use the following ``plumed.dat``::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  d1: DISTANCE ATOMS=1,2
  PRINT FILE=COLVAR ARG=d1 STRIDE=1

To restrain this distance, change the interval to 1 and append this line to ``plumed.dat``::

  RESTRAINT ARG=d1 AT=1.0 KAPPA=2.0

Notes
-----

Repeat ``plumed`` before each run that uses it.

Path-integral bias
^^^^^^^^^^^^^^^^^^

Use ``path_integral`` for one bias acting on the entire ring polymer. GPUMD evaluates the physical potential at the original coordinates of every bead.

* ``coordinate_mean`` passes the atomic centroids to PLUMED. Use atom indices 1 through :math:`N`.
* ``cv_mean`` passes :math:`P` blocks of :math:`N` atoms, one for each bead.
  Index ``b*N + i`` selects atom ``i`` (starting at 1) of bead ``b`` (starting at 0).
  Average the per-bead CVs explicitly in ``plumed.dat`` and bias the combined CV.
* For ``cv_mean``, ``path_contraction`` scales bead displacements from the centroid by :math:`\lambda\in[0,1]` before passing coordinates to PLUMED.
  Use 1 (default) for the full path or 0 for centroid coordinates.

For two beads and two atoms, use half the bead displacements::

  plumed plumed.dat 1 0 path_integral cv_mean path_contraction 0.5

Restrain the mean distance with this ``plumed.dat``::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  d0: DISTANCE ATOMS=1,2
  d1: DISTANCE ATOMS=3,4
  s: COMBINE ARG=d0,d1 COEFFICIENTS=0.5,0.5 PERIODIC=NO
  b: RESTRAINT ARG=s AT=1.0 KAPPA=2.0
  PRINT ARG=s,b.bias FILE=COLVAR STRIDE=1

Path requirements
^^^^^^^^^^^^^^^^^

* For fixed-cell ``pimd`` (including ``eco``), ``rpmd`` and ``trpmd``, use a fully periodic or fully nonperiodic orthogonal or triclinic box.
  Pressure-controlled ``pimd`` or ``pimd_scr`` requires full periodicity.
* Each atom's path, unwrapped relative to bead 0, must span less than half the cell along each periodic fractional coordinate.
* Use a fixed time step and one path bias per run. Omit ``fix``, ``move``, ``deform`` and energy-dependent PLUMED actions.
* During a temperature ramp, give temperature-dependent PLUMED actions an explicit ``TEMP`` in ``plumed.dat``.

Interpreting biased path output
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :ref:`dump_beads <kw_dump_beads>` forces include the bias contribution :math:`-P\,\partial V_{\rm bias}/\partial r_{b,i}`.
  The :ref:`thermo.out <thermo_out>` potential energy is the mean physical potential energy over the beads. Read the bias energy separately from PLUMED.
* ``KE_quantum`` uses the total bead forces.
  For ``coordinate_mean`` or zero contraction factor, each bead receives the same bias force and its direct contribution to this estimator cancels.
  For ``cv_mean`` with :math:`\lambda>0` the estimator includes the internal-mode bias contribution.
* Reported pressures and the barostat include the bias virial for centroid scaling.
  With PLUMED's affine virial :math:`W`, contracted displacements :math:`u_{b,i}` from the centroid and PLUMED forces :math:`f_{b,i}`, the contribution is

  .. math::

     W_{\rm bias} = -\mathrm{sym}\!\left(W + \sum_{b,i} u_{b,i}\otimes f_{b,i}\right).

  For centroid coordinates this reduces to :math:`-\mathrm{sym}(W)`.
