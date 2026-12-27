.. _nep_in:
.. index::
   single: nep.in (input file)

``nep.in``
==========

This file selects the model and controls NEP training or prediction.

File format
-----------

Write one keyword per line::

  keyword parameter_1 parameter_2 ...

Blank lines are ignored, and ``#`` starts a comment that extends to the end of the line.
Put the required :ref:`type <kw_type>` keyword first, followed by the settings to change from their defaults.
In particular, ``type`` must precede :ref:`cutoff <kw_cutoff>` and :ref:`spin_cutoff <kw_spin_cutoff>`.
All other keywords have defaults for ordinary NEP training.

Use :ref:`model <kw_model>` to select a model family.
The :ref:`keyword reference <nep_input_parameters>` lists the available settings by purpose.

Example
-------

The following input lists common settings for an ordinary Te-Pb NEP model explicitly.
Apart from the required species list, the values shown are the defaults::

  type        2 Te Pb
  version     4
  cutoff      8 4
  n_max       6 6
  basis_size  8 8
  l_max       4 1
  neuron      30
  lambda_e    1.0
  lambda_f    2.0
  lambda_v    0.2
  batch       1000
  population  50
  generation  100000

For a magnetic system, see the :ref:`NEP-spin training example <spin_training_example>`.

.. _nep_optimization_procedure:
.. _nep_loss_function:
.. index::
   single: NEP loss function

Training loss
-------------

:term:`SNES` [Schaul2011]_ [Fan2021]_ minimizes a weighted sum of errors and regularization terms.
For the standard energy model, the loss on a training batch is

.. math::

   L = \lambda_\mathrm{e} R_\mathrm{e}
     + \lambda_\mathrm{f} R_\mathrm{f}
     + \lambda_\mathrm{v} R_\mathrm{v}
     + \lambda_1 R_1 + \lambda_2 R_2.

The three :term:`RMSE` terms measure energy per atom (eV/atom), force components (eV/Å), and virial components per atom (eV/atom).
The regularization terms :math:`R_1` and :math:`R_2` penalize large fitted parameters.
Use :ref:`lambda_e <kw_lambda_e>`, :ref:`lambda_f <kw_lambda_f>`, and :ref:`lambda_v <kw_lambda_v>` to balance the errors and :ref:`lambda_1 <kw_lambda_1>` and :ref:`lambda_2 <kw_lambda_2>` to set the regularization.

Optional terms include :ref:`energy differences <kw_lambda_d>`, :ref:`total charge <kw_lambda_q>`, :ref:`Born effective charges <kw_lambda_z>`, :ref:`magnetic forces <kw_lambda_m>`, :ref:`torques <kw_lambda_tau>`, and :ref:`grouped magnetic responses <kw_lambda_spin_response>`.
See :ref:`loss.out <loss_out>` for the reported errors.

Model files
-----------

Training writes :ref:`nep.txt <nep_txt>` and :ref:`nep.restart <nep_restart>` every :ref:`output_interval <kw_output_interval>` generations.
For :ref:`prediction <kw_prediction>` or :ref:`scaler import <kw_import_q_scaler>`, match the model settings and element order in ``nep.txt``.
Check any reported mismatches against both explicit settings and defaults.
