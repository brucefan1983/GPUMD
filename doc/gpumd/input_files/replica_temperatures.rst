.. _replica_temperatures:
.. index::
   single: gpumd input files; replica temperatures

Replica temperature file
========================

REMD can read a temperature ladder using ``temp <filename>`` in :ref:`replica_remd`.
Supply positive temperatures in K in strictly increasing order, separated by whitespace.
Use one value per replica in NVT or one per temperature level in NPT.
Omit any initial count and start comments with ``#``.

Example
-------

For four NVT replicas::

  # Temperatures in K
  300
  340
  390
  450

Use ``ensemble nvt_bdp 300 450 100`` with this ladder.
