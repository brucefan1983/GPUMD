.. _replica_remd_nvt_output:

NVT REMD output files
=====================

For :ref:`NVT REMD <replica_remd>`, replica indices and temperature labels start at zero.
Temperatures are in K, total potential energies in eV and volumes in Å³.
On resume, GPUMD appends to the exchange, status and thermo files.

.. _replica_remd_temps:

``remd_temps.in``
-----------------

.. index::
   single: gpumd output files; remd_temps.in

Each run, including a restart, overwrites the temperature ladder in increasing order, one temperature per line.
You can reuse it as a :ref:`temperature input file <replica_temperatures>`.

.. _replica_remd_exchange:

``remd_exchange.out``
---------------------

.. index::
   single: gpumd output files; remd_exchange.out

Each row describes one attempted pair before the exchange::

  step replica_i replica_j temperature_label_i temperature_label_j target_temperature_i target_temperature_j potential_energy_i potential_energy_j log_acceptance_ratio acceptance_probability accepted

``accepted`` is 1 for acceptance and 0 for rejection. Multiple pairs may share a step.

.. _replica_remd_status:

``remd_temperature_status.out``
-------------------------------

.. index::
   single: gpumd output files; remd_temperature_status.out

Each row contains the production step followed by one temperature label per replica, in replica-index order::

  step temperature_label_of_replica_0 temperature_label_of_replica_1 ...

The mapping is recorded after any exchange at that step.
A new file starts with the initial assignments.
Rows are then recorded at exchanges, trajectory outputs and the final step.

.. _replica_remd_thermo:

``remd_thermo.out``
-------------------

.. index::
   single: gpumd output files; remd_thermo.out

Each row contains the step and three columns per replica::

  step target_temperature_0 potential_energy_0 volume_0 target_temperature_1 potential_energy_1 volume_1 ...

A new file starts with the initial state. Values are recorded after any exchange at that step.
Rows follow at exchanges, trajectory outputs, progress reports and the final step.
Use the step column for nonuniform sampling.

.. _replica_remd_ladder:

``remd_ladder.out``
-------------------

.. index::
   single: gpumd output files; remd_ladder.out

Written at completion, with one row per adjacent temperature pair::

  temp_i temp_j temperature_i temperature_j attempts accepted acceptance_ratio average_probability meets_target

``temp_i`` and ``temp_j`` are the two temperature labels.
``acceptance_ratio`` is accepted exchanges divided by attempts, and ``average_probability`` is the mean acceptance probability.
``meets_target`` is 1 for an attempted pair with acceptance ratio at least 0.2, otherwise 0.
