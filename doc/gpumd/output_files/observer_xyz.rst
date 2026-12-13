.. _observer_xyz:
.. index::
   single: observer.xyz (output file)

``observer.xyz``
================

The :ref:`dump_observer <kw_dump_observer>` command writes positions and, optionally, velocities and forces for each NEP model.
With only the main model, the file is named ``observer.xyz``.
With auxiliary models, ``observer0.xyz`` holds the results of the main model and ``observer1.xyz``, ``observer2.xyz``, ... hold those of the auxiliary models in the order listed on the ``dump_observer`` line.

File format
-----------
This file is in the `extended XYZ format <https://github.com/libAtoms/extxyz>`_.
The output mode for this file is append.
