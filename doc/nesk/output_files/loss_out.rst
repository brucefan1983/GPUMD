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

The training RMSE (``RMSE-Train`` on the screen) is the arithmetic mean of the batch band RMSEs evaluated before each update.
It uses the successive models during the epoch, rather than a single final model.

``mean_abs_parameter`` is a diagnostic, not a regularization term.

The final full-data RMSE and MAE are printed to the screen (see :ref:`nesk_model`).
