.. _nesk_loss_out:
.. index::
   single: loss.out (NeSK output file)

``loss.out``
============

This file records NeSK training metrics once per epoch.
It starts with a ``#`` header naming the columns, followed by numerical rows.

File format
-----------

Each row has five columns, in this order:

1. ``epoch``: epoch index, starting at 1.
2. ``learning_rate``: learning rate used for the updates in this epoch.
3. ``mean_abs_parameter``: mean absolute value of all trainable parameters after the epoch's updates.
4. ``band_rmse_train_batch``: mean batch band RMSE in eV over the epoch.
5. ``epoch_seconds``: elapsed time in seconds for the gradient evaluations and parameter updates in this epoch.

Interpretation
--------------

``RMSE-Train`` on the screen averages the batch band RMSEs before each update.
It excludes the dispersion term.
``mean_abs_parameter`` tracks the size of the parameters.

For accuracy of the final model, use the :ref:`full-data RMSE and MAE <nesk_model>` printed at the end of training.
