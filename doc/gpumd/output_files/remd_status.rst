.. _replica_remd_status:
.. index::
   single: gpumd output files; remd_temperature_status.out

``remd_temperature_status.out``
===============================

Each row contains the production step followed by one temperature label per replica, in replica-index order::

  step label_of_replica_0 label_of_replica_1 ...

Labels start at zero. The mapping is recorded after any exchange at that step.
A new file starts with the initial assignments.
Rows are then recorded at exchanges, trajectory outputs and the final step.
