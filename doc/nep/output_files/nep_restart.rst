.. _nep_restart:
.. index::
   single: nep.restart (output file)

``nep.restart``
===============

This file enables restarting an optimization run.
If the file is present, training will start from the state saved in this file.
The file is overwritten every :ref:`output_interval <kw_output_interval>` generations (100 by default).

The file uses the `NEP restart format
<https://github.com/brucefan1983/GPUMD/blob/master/potentials/nep/nep_model_format.md#6-neprestart>`_.

Remove this file to start a new training run rather than resuming.

For NEP-spin, keep the matching :ref:`nep.txt <nep_txt>` alongside ``nep.restart`` to restore the :ref:`descriptor scaler <nep_spin_restart>`.
Restarting begins a new generation sequence and can give a different trajectory from uninterrupted training.
