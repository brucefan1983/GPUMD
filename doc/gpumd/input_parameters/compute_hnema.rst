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
* ``first_mode`` and ``last_mode`` select an inclusive range in :ref:`eigenvector.in <eigenvector_in>`, counting from 1.
* Use ``bin_size <size>`` for a fixed number of consecutive modes per bin, or ``f_bin_size <size>`` for a frequency width in THz.
* By default all atoms participate. ``atom_range`` selects an inclusive range of type indices, counting from 0.
  Match the eigenvectors to the participating atoms in input order.

Output
------

The results are written to :ref:`kappamode.out <kappamode_out>`.

Examples
--------

Drive along :math:`x`, sample every 10 steps and output averages over 1000 steps in 1 THz bins::

   compute_hnema 10 1000 0.000008 0 0 1 27216 f_bin_size 1.0

To group ten consecutive modes per bin, use::

   compute_hnema 10 1000 0.000008 0 0 1 27216 bin_size 10

Notes
-----

This command supplies the driving field and uses the same :ref:`modal current projection <modal_current>` as GKMA.
Use a global thermostat such as ``nvt_nhc`` at constant target temperature.
Choose one modal analysis per run, either ``compute_hnema`` or ``compute_gkma``.
Selecting fewer modes reduces eigenvector storage.
