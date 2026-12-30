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
4. ``band_rmse_train_batch``: band RMSE in eV averaged over the batches in this epoch.
5. ``epoch_seconds``: elapsed time in seconds for the gradient evaluations and parameter updates in this epoch.
