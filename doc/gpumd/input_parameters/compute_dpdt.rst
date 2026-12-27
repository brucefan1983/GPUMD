.. _kw_compute_dpdt:
.. index::
   single: compute_dpdt (keyword in run.in)

``compute_dpdt``
====================

Calculate the time derivative of the total cell dipole moment using atomic Born effective charges (:term:`BEC`).

Syntax
------

::

  compute_dpdt <sampling_interval>

Parameters
----------

Set ``sampling_interval`` to a positive number of MD steps and use a fixed :ref:`time step <kw_time_step>`.
This command requires a charge NEP model.
Use a model trained and validated for BECs.

Output
------

:ref:`dpdt.out <dpdt_out>` gives the derivative and the accumulated dipole change.

Examples
--------

Sample every five steps::

   compute_dpdt 5

Notes
-----

None.
