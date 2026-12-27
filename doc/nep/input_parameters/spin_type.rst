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
Prediction and restart restore the saved selection. Any explicit list must match it.

Only selected elements contribute to magnetic losses.
Excluded elements have zero effective spins, magnetic forces and :ref:`response tangents <kw_lambda_spin_response>`.
Keep them in the input. All elements contribute to geometry, energy and atomic forces, and all ordered element pairs have fitted magnetic radial coefficients.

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
