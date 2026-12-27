.. _ediff_in:
.. index::
   single: ediff.in (input file)

``ediff.in``
============

With :ref:`lambda_d <kw_lambda_d>`, list the energy differences or other linear combinations of total energies to fit.
Each target uses the same combination of the ``energy`` values in :ref:`train.xyz or test.xyz <train_test_xyz>`.

File format
-----------

Write one combination per line::

  [+|-] <term> {+|- <term>} [w=<weight>]

* Each term is ``<name>`` or ``<coefficient>*<name>``, without spaces.
  Use the frame's ``name`` label only once per line, ignoring letter case.
* The coefficient defaults to 1. Use a nonzero real number or a fraction of two real numbers, e.g., ``1/3``.
* Separate the operators ``+`` and ``-`` from the terms with spaces.
  A field starting with ``#`` begins a comment.
* An optional positive weight (default 1) multiplies the squared error.

Include at least two structures and balance each element's atom count.
For each element the coefficient-weighted sum of counts must vanish within :math:`10^{-6}` atoms.

Use distinct structures.
The comparison checks element and atom order, positions, boundary conditions and periodic cell, with a tolerance of :math:`10^{-5}` Å for lengths.
Changing only ``charge`` is insufficient.
Identical geometries can differ in electronic temperature for ``nep_temperature`` or in effective moments for ``nep_spin`` (component tolerance :math:`10^{-5}\,\mu_\mathrm{B}`).
Moments excluded by :ref:`spin_type <kw_spin_type>` count as zero.
Check for duplicates related by atom permutations or lattice translations yourself.

Example
-------

::

  # Oxygen vacancy formation and migration energies
  vac_O + 1/2*O2 - ideal
  vac_O_saddle - vac_O w=2
  # Vacancy formation in a single-element crystal
  vac31 - 31/32*bulk32

Training and test combinations
------------------------------

A combination contributes to ``rmse_ediff_train`` in :ref:`loss.out <loss_out>` if all names occur in ``train.xyz`` and to ``rmse_ediff_test`` if all occur in ``test.xyz``.
It can contribute to both, but only training combinations enter the loss.
``nep`` reports how many combinations it skips because neither file contains all the names.
