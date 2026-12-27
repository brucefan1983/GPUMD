.. _kw_deform:
.. index::
   single: deform (keyword in run.in)

``deform``
==============

Deform the simulation cell at every step of the current run.
For an immediate change, use :ref:`change_box <kw_change_box>`.

Syntax
------

::

  deform <component> <increment> [<component> <increment> ...]
  deform <increment> <enable_x> <enable_y> <enable_z>
  deform <dx> <dy> <dz> <enable_x> <enable_y> <enable_z>

Parameters
----------

Give signed increments in Å per step.

* In the component form, specify each component at most once.
  For cell vectors written as columns :math:`[\mathbf a,\mathbf b,\mathbf c]`,
  ``xx``, ``yy``, ``zz``, ``xy``, ``xz`` and ``yz`` refer to
  :math:`a_x,b_y,c_z,b_x,c_x,c_y`, respectively.
  The last three are tilt lengths. In :ref:`change_box <kw_change_box>`, shear inputs are dimensionless.
* For an orthogonal box, the last two forms set a common increment or three separate length increments.
  Use 1 to enable each direction or 0 to leave it unchanged by ``deform``.

Every axis in a specified component must be periodic. For example, ``xy`` requires periodic x and y.

Output
------

None.

Examples
--------

Stretch a 100 Å box by 10% along x over one million steps.
At a time step of 1 fs, the engineering strain rate is :math:`10^8\,\mathrm{s}^{-1}`::

  ensemble npt_scr 300 300 100 0 0 0 100 100 100 1000
  deform xx 0.00001
  run 1000000

The equivalent length-only command is ``deform 0.00001 1 0 0``.

Combine tension, compression and shear::

  ensemble nvt_nhc 300 300 100
  deform xx 0.00001 yy -0.000005 xy 0.00002
  run 100000

Notes
-----

* Repeat ``deform`` for each run that needs it. The final cell carries over.
* Use NVE, :ref:`standard NVT <kw_ensemble_standard>`, ``nvt_qtb``, ``npt_ber`` or ``npt_scr``.
* For NPT, use three or six target pressure components. Three require an orthogonal box and diagonal deformation. Six require the component form.
  Pressure control is disabled on deformed components.
* Limit cumulative shear to avoid excessively skewed cells. GPUMD does not automatically flip the box.
