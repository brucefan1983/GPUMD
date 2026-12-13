.. _observer_out:
.. index::
   single: observer.out (output file)

``observer.out``
================

The :ref:`dump_observer <kw_dump_observer>` command appends the thermodynamic quantities of each NEP model at the specified interval.
With only the main model, the file is named ``observer.out``.
With auxiliary models, ``observer0.out`` holds the results of the main model and ``observer1.out``, ``observer2.out``, ... hold those of the auxiliary models in the order listed on the ``dump_observer`` line.

See :ref:`thermo.out <thermo_out>` for the file format.
Under PIMD, each row holds the temperature and kinetic energy of the centroid velocities, and the potential energy and pressure evaluated at the centroid.
