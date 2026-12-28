.. _nesk_model:

Model and training
==================

NeSK fits a Slater-Koster tight-binding Hamiltonian to reference bands.
It uses NEP descriptors of atomic environments to predict onsite energies and hopping integrals.

Descriptors and basis
---------------------

* Set the orders of the radial and angular descriptors with :ref:`n_max <kw_nesk_n_max>` and :ref:`l_max <kw_nesk_l_max>`.
  :ref:`basis_size <kw_nesk_basis_size>` controls the radial expansions.
  The trained model stores the descriptor scaling determined from the training structures.
* Choose the same orbital :ref:`basis <kw_nesk_basis>` for all atoms.
  For :math:`N` atoms with :math:`M` orbitals each, the orthogonal Hamiltonian gives :math:`NM` bands per k-point.
* A network for each element predicts one onsite energy per orbital shell.
  A second network for each element pair uses the mean descriptor of the two atoms to determine the environment dependence of the hopping integrals.
  :ref:`neuron <kw_nesk_neuron>` sets the two hidden-layer sizes.
* :ref:`cutoff <kw_nesk_cutoff>` sets the radial, angular and hopping ranges.
  All periodic image bonds within the hopping cutoff contribute to the Hamiltonian.

Band selection and accuracy
---------------------------

:ref:`band_range <kw_nesk_band_range>` matches the lowest model eigenvalues at each k-point to consecutive reference bands starting at :math:`b_\mathrm{min}`.
For a :ref:`batch <kw_nesk_batch>` of k-points :math:`K` from one structure, the band RMSE is

.. math::

   R_\mathrm{band} =
   \sqrt{\frac{\displaystyle\sum_{k\in K}\sum_{n=0}^{B-1}
   w_n\left(E_n^\mathrm{NeSK}(k)-E_{b_\mathrm{min}+n}^\mathrm{ref}(k)\right)^2}
   {\displaystyle |K|\sum_{n=0}^{B-1}w_n}}.

Here :math:`w_n` comes from :ref:`band_weight <kw_nesk_band_weight>` and :math:`B` is the number of bands active in the current :ref:`epoch <kw_nesk_epoch>`.
Training with AdamW minimizes the sum of this error and a dispersion RMSE comparing band slopes between pairs of sampled k-points.
A batch with one k-point has no dispersion term.
:ref:`loss.out <nesk_loss_out>` reports the band RMSE alone.

Final evaluation uses the global energy shift in :ref:`nesk.txt <nesk_txt>`, all selected bands and all supplied k-points.
The final RMSE is the square root of the mean of the structure mean squared errors.
The MAE averages the structure mean absolute errors.
Both use the same band weights and give each structure equal weight.
