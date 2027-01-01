.. _kw_atomic_v:
.. index::
   single: atomic_v (keyword in nep.in)

``atomic_v``
================

Select global or atomic targets for ``nep_dipole`` and ``nep_polarizability``.

Syntax
------

::

  atomic_v <mode>

Parameters
----------

Use ``0`` to fit the global tensor (default) or ``1`` to fit atomic tensors.
During training both modes require the global :ref:`header field <train_test_xyz>`.

Output
------

See :ref:`tensor prediction files <nep_tensor_files>` for the row counts and normalization in each mode.

Examples
--------

::

  atomic_v 0

Notes
-----

None.
