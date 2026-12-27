.. _kw_compute_hnemdec:
.. _hnemdec:
.. index::
   single: compute_hnemdec (keyword in run.in)
   single: HNEMDEC

``compute_hnemdec``
=======================

Compute Onsager coefficients for multicomponent thermal transport using the Evans-Cummings algorithm (HNEMDEC).

Syntax
------

.. code::

   compute_hnemdec <driving_force> <output_interval> <Fe_x> <Fe_y> <Fe_z>

Parameters
----------

``driving_force`` selects the current driven by the field ``Fe_x Fe_y Fe_z``.

* ``0`` drives the heat current. Enter the field in Å\ :sup:`-1`.
* A positive index :math:`i` drives the momentum current of the :math:`i`-th element. Enter the field in eV/Å.
  Count from 1 in the potential file's element list. For a compacted NEP model, use the active type order printed at initialization.

Include each element in the system and use one mass per element.
Set ``output_interval`` to a positive number of MD steps per output block.

Output
------

The block averages are appended to :ref:`onsager.out <onsager_out>`, which describes matrix assembly, unit conversion and calculation of the thermal conductivity.

Examples
--------

For a binary system, run these two calculations separately at the same thermodynamic state.
First apply thermal driving along :math:`x`::

   compute_hnemdec 0 1000 0.00001 0 0

Save the output, then apply diffusive driving to the first element along the same axis::

   compute_hnemdec 1 1000 0.00001 0 0

Notes
-----

For :math:`M` components, combine one thermal drive with :math:`M-1` independent diffusive drives per direction.
Use a fixed time step, a weak field and a global thermostat such as ``nvt_nhc`` at constant target temperature.
