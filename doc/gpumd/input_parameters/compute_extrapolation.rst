.. _kw_compute_extrapolation:
.. index::
   single: compute_extrapolation (keyword in run.in)

``compute_extrapolation``
=============================

Select structures using the maximum NEP extrapolation grade :math:`\gamma` relative to a training set.
Large grades can indicate larger energy and force errors.
For related methods see [Podryabinkin2023]_ and [Lysogorskiy2023]_.

Syntax
------

::

  compute_extrapolation nep_file <nep_file> asi_file <asi_file> [<option> <value> ...]

Parameters
----------

* ``nep_file`` selects an independent :ref:`NEP model <nep_txt>` (``nep``, ``nep_dipole`` or ``nep_polarizability``).
* ``asi_file`` is the active set inversion file. Generate it with ``select_active.py`` from `nep_extrapolation <https://github.com/psn417/nep_extrapolation>`_.

Optional settings:

* ``gamma_low`` (default 0) is the minimum grade for output.
* Above ``gamma_high`` (default ``1e100``), save immediately and stop, regardless of ``dump_interval``.
* ``check_interval`` sets the number of MD steps between checks and ``dump_interval`` the minimum steps between writes. Both are positive integers and default to 1.

Output
------

.. only:: html

   .. index:: !extrapolation_dump.xyz

.. _extrapolation_dump_xyz:

Selected structures are appended to ``extrapolation_dump.xyz`` in extended XYZ format.
The frame header gives ``max_gamma``. Each atom has a ``gamma`` field.

Examples
--------

Check every ten steps, save grades of at least 5 and stop above 10::

   compute_extrapolation nep_file nep.txt asi_file active_set.asi gamma_low 5 gamma_high 10 check_interval 10

Notes
-----

None.
