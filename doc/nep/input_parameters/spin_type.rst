.. _kw_spin_type:
.. index::
   single: spin_type (keyword in nep.in)

``spin_type``
======================

Select the atom types that have independent spin degrees of freedom.

Syntax
------

::

  spin_type <species1> [<species2> ...]

Parameters
----------

List one or more distinct elements from :ref:`type <kw_type>` (default all).
Prediction, restart and scaler import restore the saved selection. Any explicit list must match it.

Only selected elements contribute to magnetic losses.
Keep all elements in the input for the geometry, energy and atomic forces.
Unselected elements have zero effective spins, magnetic forces and :ref:`response tangents <kw_lambda_spin_response>`.

Output
------

None.

Examples
--------

::

  spin_type Fe

Notes
-----

None.
