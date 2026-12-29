.. _kw_lambda_d:
.. index::
   single: lambda_d (keyword in nep.in)

``lambda_d``
================

Weight differences and other linear combinations of total energies in the :ref:`training loss <nep_loss_function>`.

Syntax
------

::

  lambda_d <weight>

Parameters
----------

Set a positive weight during energy-model training. This term is off by default.
Label each participating structure with ``name=<label>`` in the header of its :ref:`train.xyz or test.xyz <train_test_xyz>` frame.

.. index::
   single: ediff.in (input file)

.. _ediff_in:

``ediff.in``
^^^^^^^^^^^^

Write one combination per line, using the structure names to refer to their total energies::

  [+|-] <term> {+|- <term>} [w=<weight>]

* Each term is ``<name>`` or ``<coefficient>*<name>`` without spaces. Use each name once per line, ignoring case.
* The coefficient defaults to 1. Use a nonzero real number or a fraction such as ``1/3``.
* Separate ``+`` and ``-`` from the terms with spaces. A field starting with ``#`` begins a comment.
* The optional positive weight ``w`` (default 1) multiplies the squared error.

Combine at least two distinct structures and balance the atom count of each element.
For identical geometries, vary the electronic temperature for ``nep_temperature`` or the :ref:`active moments <kw_spin_type>` for ``nep_spin``.
Include at least one combination with all its structures in ``train.xyz``.

Output
------

:ref:`loss.out <loss_out>` reports ``rmse_ediff_train`` for combinations entirely in ``train.xyz`` and ``rmse_ediff_test`` for those entirely in ``test.xyz``.
Only training combinations enter the loss.

Examples
--------

In ``nep.in``::

  lambda_d 1.0

In ``ediff.in``::

  # Oxygen vacancy formation and migration energies
  vac_O + 1/2*O2 - ideal
  vac_O_saddle - vac_O w=2
  # Vacancy formation in a single-element crystal
  vac31 - 31/32*bulk32

Notes
-----

For the :math:`N_\mathrm{comb}` combinations in a batch, the loss contribution is

.. math::

   \lambda_d \sqrt{\frac{1}{N_\mathrm{comb}} \sum_k w_k
   \left[ \sum_i c_{ki} \left( E_i - E_i^\mathrm{tar} \right) \right]^2}.

Here :math:`E_i` and :math:`E_i^\mathrm{tar}` are predicted and target total energies in eV,
:math:`c_{ki}` is the coefficient of structure :math:`i` and :math:`w_k` is the combination weight.
Balancing the element counts cancels element-specific energy offsets.
Structure weights ``weight`` and ``energy_weight`` do not affect this term.

Structures linked by training combinations stay together, so a batch can exceed the requested :ref:`batch <kw_batch>` size.
