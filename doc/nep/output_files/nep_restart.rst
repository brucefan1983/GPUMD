.. _nep_restart:
.. index::
   single: nep.restart (output file)

``nep.restart``
===============

Training overwrites this `NEP restart file <https://github.com/brucefan1983/GPUMD/blob/master/potentials/nep/nep_model_format.md#6-neprestart>`_ every :ref:`output_interval <kw_output_interval>` generations.

* To start afresh, remove ``nep.restart``.
* To resume, keep ``nep.restart``, match the original architecture and element order, and remove :ref:`fine_tune <kw_fine_tune>`.
  To retain the ordinary NEP descriptor normalization, also supply the matching :ref:`nep.txt <nep_txt>` and set :ref:`import_q_scaler 1 <kw_import_q_scaler>`.
* For NEP-spin, always keep the matching ``nep.txt`` to restore the :ref:`descriptor scaler <nep_spin_restart>`.

A restart begins a new generation sequence and can give a different trajectory from uninterrupted training.
