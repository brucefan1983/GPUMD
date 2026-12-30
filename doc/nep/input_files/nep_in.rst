.. _nep_in:
.. index::
   single: nep.in (input file)

``nep.in``
==========

This file selects the model and controls NEP training or prediction.

File format
-----------

Write one keyword per line.
Blank lines are ignored. Leave a space before ``#`` for an inline comment.
Start with :ref:`type <kw_type>`, which must precede :ref:`cutoff <kw_cutoff>` and :ref:`spin_cutoff <kw_spin_cutoff>`.
For ordinary NEP training, all other :ref:`keywords <nep_input_parameters>` have defaults.
Use :ref:`model <kw_model>` to change the model family.

Example
-------

For the :ref:`PbTe example in train.xyz <train_test_xyz>`, use a radial cutoff of 8 Å, an angular cutoff of 4 Å and 30 hidden neurons::

  type    2 Te Pb
  cutoff  8 4
  neuron  30

See the `complete PbTe training example <https://github.com/brucefan1983/GPUMD/tree/master/examples/nep_train>`_ or the :ref:`NEP-spin example <spin_training_example>`.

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
The regularization terms :math:`R_1` and :math:`R_2` are the mean absolute value and root mean square of the fitted parameters, respectively.
Use :ref:`lambda_e <kw_lambda_e>`, :ref:`lambda_f <kw_lambda_f>`, and :ref:`lambda_v <kw_lambda_v>` to balance the errors and :ref:`lambda_1 <kw_lambda_1>` and :ref:`lambda_2 <kw_lambda_2>` to set the regularization.

Optional terms include :ref:`energy differences <kw_lambda_d>`, :ref:`total charge <kw_lambda_q>`, :ref:`Born effective charges <kw_lambda_z>`, :ref:`magnetic forces <kw_lambda_m>`, :ref:`torques <kw_lambda_tau>`, and :ref:`grouped magnetic responses <kw_lambda_spin_response>`.
See :ref:`loss.out <loss_out>` for the reported errors.

Model files
-----------

Use :ref:`output_interval <kw_output_interval>` to set how often training saves :ref:`nep.txt <nep_txt>` and :ref:`nep.restart <nep_restart>`.
For :ref:`prediction <kw_prediction>` or :ref:`scaler import <kw_import_q_scaler>`, match the element order and model settings in ``nep.txt``, including defaults.
