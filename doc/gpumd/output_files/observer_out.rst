.. _observer_out:
.. index::
   single: observer.out (output file)

``observer.out``
================

The :ref:`dump_observer <kw_dump_observer>` command appends one row per sample to each model's file.

File format
-----------

Read the same 18 columns as in :ref:`thermo.out <thermo_out>`, without a ``#`` header.

Under PIMD, each row holds the temperature and kinetic energy of the centroid velocities, and the potential energy and pressure evaluated at the centroid.
