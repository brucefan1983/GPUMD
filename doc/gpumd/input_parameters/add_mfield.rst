.. _kw_add_mfield:
.. index::
   single: add_mfield (keyword in run.in)

``add_mfield``
==================

Apply a constant external magnetic induction to an atom group or a fractional-coordinate region.

Syntax
------

::

  add_mfield <group_method> <group_id> <Bx> <By> <Bz>
  add_mfield region <amin> <amax> <bmin> <bmax> <cmin> <cmax> <Bx> <By> <Bz>

Parameters
----------

Supply a Spin potential and ``spin:R:3`` in :ref:`model.xyz <model_xyz>`.
Enter the three components of magnetic induction in tesla. The field acts on selected atoms whose elements belong to the model's ``spin_type``.

* A group follows the selected atom identities as they move.
* A region selects atoms by their current fractional coordinates along the cell vectors after periodic wrapping.
  Each interval includes its lower bound and excludes its upper bound, with :math:`0\leq s_{\min}<s_{\max}\leq1`.

Output
------

The reported magnetic force includes :math:`\Delta\mathbf H=5.7883818060\times10^{-5}\mathbf B` in eV per :math:`\mu_B` for :math:`\mathbf B` in T.
The energy includes the Zeeman term :math:`-\mathbf S\cdot\Delta\mathbf H` in eV for a spin in :math:`\mu_B`.
There is no direct mechanical force or virial contribution.

Examples
--------

Apply 10 T along z to group 0 of grouping method 0::

  add_mfield 0 0 0 0 10

Apply the same field in the first half of the cell along a::

  add_mfield region 0 0.5 0 1 0 1 0 0 10

Notes
-----

* Overlapping fields add. Fields apply during dynamics only, even when declared before ``minimize spin_fire``.
* An atom crossing a region boundary experiences an abrupt change in Zeeman energy without a compensating impulse. This can change the total energy.
