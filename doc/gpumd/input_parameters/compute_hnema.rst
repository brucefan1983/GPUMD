.. _kw_compute_hnema:
.. _hnema:
.. index::
   single: compute_hnema (keyword in run.in)
   single: Homogeneous nonequilibrium modal analysis

``compute_hnema``
=====================

Compute modal contributions to thermal conductivity by homogeneous nonequilibrium modal analysis (HNEMA) [Gabourie2021]_.

Syntax
------

.. code::

   compute_hnema <sample_interval> <output_interval> <Fe_x> <Fe_y> <Fe_z> <first_mode> <last_mode> <bin_option> <size> [atom_range <first_type> <last_type>]

Parameters
----------

* ``sample_interval`` is the number of MD steps between samples. It must divide ``output_interval``, the number of steps per output block.
* ``Fe_x``, ``Fe_y`` and ``Fe_z`` specify the driving field in Å\ :sup:`-1`. Use a small positive field along a single axis, as in :ref:`compute_hnemd <kw_compute_hnemd>`.
* Mode indices start at 1 and atom type indices at 0.
  Follow :ref:`compute_gkma <kw_compute_gkma>` for the inclusive ranges, eigenvector order and choice of ``bin_size`` (modes) or ``f_bin_size`` (THz).

Output
------

The results are written to :ref:`kappamode.out <kappamode_out>`.

Examples
--------

Drive along :math:`x`, sample every 10 steps and output averages over 1000 steps in 1 THz bins::

   compute_hnema 10 1000 0.000008 0 0 1 27216 f_bin_size 1.0

Notes
-----

Use a fixed time step and a global thermostat at constant target temperature.
This command supplies the driving field and uses the :ref:`modal current projection <modal_current>`.
Use ``compute_hnema`` as the only modal analysis and driving command in this run.
