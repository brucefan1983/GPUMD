.. _kw_dftd3:
.. index::
   single: dftd3 (keyword in run.in)

``dftd3``
=============

Add a two-body DFT-D3 dispersion correction to NEP.
Use a model trained without a dispersion correction to avoid counting it twice.

Syntax
------

::

  dftd3 <functional> <potential_cutoff> <coordination_number_cutoff> [zero|bj]

Parameters
----------

* ``functional`` is the exchange-correlation functional used for the training data.
* ``potential_cutoff`` and ``coordination_number_cutoff`` are the cutoffs in Å for the D3 interaction and coordination numbers, respectively.
* The default Becke-Johnson damping (``bj``) uses the `BJ parameters <https://www.chemiebn.uni-bonn.de/pctc/mulliken-center/software/dft-d3/functionalsbj>`_ [Grimme2011]_.
  Zero damping (``zero``) supports elements H through Rn [Grimme2010]_.

For zero damping, choose one of the following functionals (case-insensitive, ``hf`` denotes Hartree-Fock): ``slaterdiracexchange``, ``blyp``, ``bp86``, ``b97d``, ``revpbe``, ``pbe``, ``pbesol``, ``rpw86pbe``, ``rpbe``, ``tpss``, ``b3lyp``, ``pbe0``, ``hse06``, ``revpbe38``, ``pw6b95``, ``tpss0``, ``b2plyp``, ``pwpb95``, ``b2gpplyp``, ``ptpss``, ``hf``, ``mpwlyp``, ``bpbe``, ``bhlyp``, ``tpssh``, ``pwb6k``, ``b1b95``, ``bop``, ``olyp``, ``opbe``, ``ssb``, ``revssb``, ``otpss``, ``b3pw91``, ``revpbe0``, ``pbe38``, ``mpw1b95``, ``mpwb1k``, ``bmk``, ``camb3lyp``, ``lcwpbe``, ``m05``, ``m052x``, ``m06l``, ``m06``, ``m062x``, ``m06hf``, ``hcth120``.
If the functional is not available for the chosen damping, or the system contains an unsupported element, the run stops with an error message.

Output
------

None.

Examples
--------

Use PBE with BJ damping and cutoffs of 12 and 6 Å::

  dftd3 pbe 12 6

For zero damping, append ``zero``.

Notes
-----

* Specify ``dftd3`` at most once. Check convergence with both cutoffs.
* For ``qnep1``, ``qnep2`` and ``qnep3``, omit the damping argument to use the required BJ damping.
* ``dftd3`` is incompatible with ``nep_spin``, ``nep_vdw`` and ``qnep3_vdw``.
