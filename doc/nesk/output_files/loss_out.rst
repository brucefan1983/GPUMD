.. _nesk_loss_out:
.. index::
   single: loss.out (NeSK output file)

``loss.out``
============

This file records NeSK training metrics once per epoch.
It starts with a ``#`` header naming the columns, followed by numerical rows.

File format
-----------

Without a test set, each row has seven columns, in this order:

1. ``epoch``: epoch index, starting at 1.
2. ``learning_rate``: learning rate used for the updates in this epoch.
3. ``train_batch_loss``: mean batch loss in eV over the epoch.
4. ``mean_abs_parameter``: mean absolute value of all trainable parameters after the epoch's updates.
5. ``band_rmse_train_batch``: mean batch band RMSE in eV over the epoch.
6. ``dispersion_rmse_train_batch``: mean batch dispersion RMSE in eV Angstrom over the epoch.
7. ``epoch_seconds``: elapsed time in seconds for the gradient evaluations and parameter updates in this epoch.

When ``test.xyz`` is supplied, two columns are inserted immediately before ``epoch_seconds``:

* ``band_rmse_test``: band RMSE in eV over the complete test set.
* ``dispersion_rmse_test``: dispersion RMSE in eV Angstrom over the complete test set.

The file therefore has nine columns with a test set.
``epoch_seconds`` excludes test-set evaluation and output.

Interpretation
--------------

The three training metrics are arithmetic means of the batch metrics evaluated before each update.
They sample successive parameter values during the epoch and use the bands active under :ref:`band_curriculum <kw_nesk_band_curriculum>`.
They are not a full training-set evaluation with a single fixed model.
The test errors are evaluated with the parameters at the end of the epoch, using all test structures, all their k-points, and the full selected band range.

The batch loss is the band RMSE plus the :ref:`dispersion weight <kw_nesk_dispersion>` times the dispersion RMSE.
The dispersion columns are zero when that term is disabled.
:ref:`Weight decay <kw_nesk_weight_decay>` acts in the AdamW update and is not added to the reported loss.
``mean_abs_parameter`` is a diagnostic, not a regularization term.

At the end of training, full-data errors for the final model are printed to the screen, and its predictions are written to :ref:`band_train.out and band_test.out <nesk_band_out>`.
