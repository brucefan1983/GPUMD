.. _nep_spin:
.. _kw_spin_version:
.. index::
   single: spin_version (keyword in nep.in)
   single: NEP-spin

``spin_version``
================

This keyword selects the magnetic descriptor version for ``model nep_spin`` [ChenSpin2026]_.

Syntax
------

::

  spin_version <version>

Parameters
----------

The only supported value is ``1`` (default).
If you specify ``spin_version``, also specify ``model nep_spin``.
The two lines may appear in either order.

Provide the Cartesian moments ``spin:R:3`` in every :ref:`training frame <train_test_xyz>`.
Add ``mforce:R:3`` to fit :ref:`magnetic forces <kw_lambda_m>` or :ref:`torques <kw_lambda_tau>`.

Output
------

None.

Examples
--------

.. _spin_training_example:

Train a model with active spins on Fe and the default magnetic descriptors::

  type          3 Fe Bi O
  model         nep_spin
  spin_version  1
  cutoff        6 5
  n_max         4 4
  l_max         4 1
  spin_type     Fe
  spin_cutoff   6
  lambda_m      1

Notes
-----

.. _nep_spin_contractions:
.. _nep_spin_dimensions:

Magnetic descriptors
^^^^^^^^^^^^^^^^^^^^

NEP-spin adds magnetic components to the :ref:`structural descriptor <nep_model_dimensions>`.
The network fits a single energy surface for the atomic positions and magnetic moments.
Atomic and magnetic forces are derivatives of this energy.

:ref:`spin_n_max <kw_spin_n_max>`, :ref:`spin_l_max <kw_spin_l_max>`, :ref:`spin_order <kw_spin_order>` and :ref:`spin_soc <kw_spin_soc>` determine the magnetic dimension.
The defaults give 34 magnetic components, or 31 with ``spin_soc 0``.
The maximum is 236 magnetic and 339 total components.
``nep`` reports both structural and magnetic counts at startup.

Use a single pair of structural :ref:`cutoffs <kw_cutoff>`.
:ref:`spin_cutoff <kw_spin_cutoff>` may vary by element.
For :ref:`ZBL <kw_zbl>`, use the universal form.
If you enable ``q123`` or ``q233``, use a structural ``l_max`` of at least 3. For ``q134``, use at least 4.
For prediction, scaler import and restart, use a matching :ref:`nep.txt <nep_txt>`.
