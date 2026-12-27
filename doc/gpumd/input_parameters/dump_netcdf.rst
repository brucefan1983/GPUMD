.. _kw_dump_netcdf:
.. index::
   single: dump_netcdf (keyword in run.in)

``dump_netcdf``
===================

Write per-atom data to a user-specified NetCDF trajectory file based on the
`AMBER 1.0 conventions <http://ambermd.org/netcdf/nctraj.pdf>`_.

Syntax
------

::

   dump_netcdf <interval> <filename> [<options> ...]

Parameters
----------

Write a frame to ``filename`` every ``interval`` MD steps (positive integer).
Choose the quantities listed under Output and any of these options:

* ``group <grouping_method> <group_id>`` selects a nonempty :ref:`group <grouping_methods>`. The default is all atoms.
* ``precision single`` (default) or ``precision double`` selects 32- or 64-bit per-atom floating-point data.
* ``compression none`` (default) writes uncompressed CDF-2 files with 64-bit offsets.
  For NetCDF4/HDF5, use ``compression deflate <level>`` with an integer from 0 (uncompressed) to 9 (highest compression).
  This requires NetCDF-C with HDF5 and zlib support.

.. _netcdf_trajectory:

Output
------

Each frame contains atom types (``type``) and positions (``coordinates``, Å).
The ``time`` (ps), ``cell_lengths`` (Å) and ``cell_angles`` (degrees) are always double precision.
Check the ``units`` attributes when comparing AMBER and GPUMD quantities.

.. list-table::
   :header-rows: 1
   :widths: 22 26 34 18

   * - Argument
     - Variable
     - Dimensions
     - Unit
   * - ``velocity``
     - ``velocities``
     - ``(frame, atom, spatial)``
     - Å/ps
   * - ``force``
     - ``forces``
     - ``(frame, atom, spatial)``
     - kcal/mol/Å
   * - ``unwrapped_position``
     - ``unwrapped_coordinates``
     - ``(frame, atom, spatial)``
     - Å
   * - ``unwrapped_position_only``
     - ``coordinates`` (unwrapped)
     - ``(frame, atom, spatial)``
     - Å
   * - ``potential``
     - ``potential_energy``
     - ``(frame, atom)``
     - eV
   * - ``charge``
     - ``charge``
     - ``(frame, atom)``
     - e
   * - ``bec``
     - ``bec``
     - ``(frame, atom, spatial, spatial)``
     - e
   * - ``virial``
     - ``virial``
     - ``(frame, atom, spatial, spatial)``
     - eV
   * - ``mass``
     - ``mass``
     - ``(frame, atom)``
     - amu
   * - ``group_labels``
     - ``group_labels``
     - ``(atom, grouping_method)``
     - --

Positions are wrapped by default.
Use ``unwrapped_position`` for both representations or ``unwrapped_position_only`` for unwrapped coordinates with the global attribute ``position_mode=unwrapped``.
Choose at most one of these options.

GPUMD rotates vectors and tensors into the standard AMBER cell orientation.
Tensor indices are in row-major order. Cell lengths are zero along nonperiodic directions.
The ``type`` and optional ``mass`` variables are written per frame to track species changes in MC.
For compacted NEP models, use the type mapping printed at startup.
Group labels are written once and require a grouping method in ``model.xyz``.

Examples
--------

Write all positions and velocities in double precision::

   dump_netcdf 1000 movie.nc velocity precision double

Write two groups at different intervals with lossless compression::

   dump_netcdf 10 group_0.nc group 0 0 velocity compression deflate 1
   dump_netcdf 25 group_1.nc group 0 1 velocity compression deflate 1

Notes
-----

* Build GPUMD with :ref:`NetCDF support <netcdf_setup>`.
  View trajectories with `VMD <https://www.ks.uiuc.edu/Research/vmd/>`_ or `OVITO <https://ovito.org/>`_.
* Use a distinct filename for each command in a run. Repeat the command for each run to append frames.
  Appending requires the same atom count, group, position mode, quantities, precision and compression settings.
  Choose a new filename when changing these settings.
* Across separate executions, frame numbering continues in an existing file but simulation time restarts.
* ``charge`` uses the model charges when available, otherwise the charges in :ref:`model.xyz <model_xyz>`.
  ``bec`` requires qNEP. For meaningful :term:`BEC` values, use a model trained and validated for this target.
