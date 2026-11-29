.. _nesk_model:

Model and training loss
=======================

NeSK (Neural Slater-Koster) combines NEP descriptors of atomic environments
with a Slater-Koster tight-binding Hamiltonian.
The descriptors determine environment-dependent onsite energies and hopping
integrals; diagonalizing the Hamiltonian gives the electronic bands.
Training adjusts the descriptor and neural-network parameters to reproduce
reference band energies.

Atomic environments and hopping integrals
-----------------------------------------

Each atom has a descriptor vector containing two-body radial components and
three-body angular components.
The radial functions are expanded in a basis with trainable coefficients for
each ordered pair of central and neighbor species.
The descriptor dimensions and radial expansions are controlled by
:ref:`n_max <kw_nesk_n_max>`, :ref:`basis_size <kw_nesk_basis_size>`, and
:ref:`l_max <kw_nesk_l_max>`.
Descriptor scaling is determined from the training structures and is stored
with the trained model.

A species-dependent neural network maps the scaled descriptor
:math:`\widetilde{\mathbf q}_i` to the onsite energies of atom :math:`i`.
There is one onsite energy for each orbital shell: all three :math:`p`
orbitals share one value, and all five :math:`d` orbitals share one value
when the basis includes that shell.

For each unordered element pair, a second neural network takes the mean
descriptor :math:`(\widetilde{\mathbf q}_i+\widetilde{\mathbf q}_j)/2`
and produces environment factors :math:`e_n^{ij}`.
The hopping integral for Slater-Koster channel :math:`\mu` has the form

.. math::

   V_\mu^{ij}(r_{ij}) = f_{\mathrm h}(r_{ij})
   \left[b_\mu + \sum_n W_{\mu n} e_n^{ij}
   \frac{g_n^{t_i t_j}(r_{ij})+g_n^{t_j t_i}(r_{ij})}{2}\right],

where :math:`t_i` is the species of atom :math:`i`,
:math:`g_n^{t_i t_j}` is the radial function used in the descriptors, and
:math:`W_{\mu n}` and :math:`b_\mu` are trainable parameters for the element pair.
The hopping cutoff function is

.. math::

   f_{\mathrm h}(r)=1-10x^3+15x^4-6x^5,
   \qquad x=r/r_{\mathrm{c,h}},\quad 0\leq x<1,

and is zero for :math:`r\geq r_{\mathrm{c,h}}`.
The radial, angular, and hopping cutoffs are specified with
:ref:`cutoff <kw_nesk_cutoff>`.
Both neural networks have one hidden layer with a hyperbolic-tangent
activation; :ref:`neuron <kw_nesk_neuron>` controls their respective widths.

Hamiltonian and bands
---------------------

The :ref:`basis <kw_nesk_basis>` keyword selects the orbitals on every atom:

.. list-table::
   :header-rows: 1
   :widths: 28 47 25

   * - Keyword value
     - Orbital shells
     - Orbitals per atom
   * - ``sp3``
     - :math:`s,p`
     - 4
   * - ``sp3sstar``
     - :math:`s,p,s^*`
     - 5
   * - ``sp3d5``
     - :math:`s,p,d`
     - 9
   * - ``sp3d5sstar``
     - :math:`s,p,d,s^*`
     - 10

Slater-Koster angular factors convert the hopping integrals into matrix
elements between orbitals using the direction of each bond.
The periodic Hamiltonian includes all image bonds within the hopping cutoff.
In the cell-periodic orbital convention used here, a bond from atom
:math:`i` to an image of atom :math:`j` displaced by the lattice translation
:math:`\mathbf R` contributes

.. math::

   H_{i\alpha,j\beta}(\mathbf k)
   \mathrel{+}= t_{i\alpha,j\beta}(\mathbf R)
   e^{-i\mathbf k\cdot\mathbf R},

together with its Hermitian conjugate.
The diagonal also contains the onsite energies.
The orbital basis is orthogonal, and the bands are the eigenvalues of

.. math::

   H(\mathbf k)\mathbf u_n(\mathbf k)
   = E_n(\mathbf k)\mathbf u_n(\mathbf k).

Input :math:`\mathbf k` points use fractional reciprocal-lattice coordinates;
the reciprocal vectors include :math:`2\pi`.
The eigenvalues are ordered from lowest to highest at each :math:`\mathbf k`
point.
For a structure containing :math:`N` atoms and :math:`M` orbitals per atom,
the Hamiltonian has dimension :math:`NM`.

Band selection and loss
-----------------------

Let :math:`B` be the number of selected bands and :math:`b_{\min}` the
lower reference-band index specified by :ref:`band_range <kw_nesk_band_range>`.
The lowest :math:`B` model eigenvalues are compared with reference bands
:math:`b_{\min},\ldots,b_{\min}+B-1`.
The comparison follows the band index at each :math:`\mathbf k` point.
Reference data should therefore use a consistent band ordering and energy
zero; the supplied energies enter the loss directly.

For :math:`S` structures in a training batch, the band RMSE is

.. math::

   L_{\mathrm{band}} =
   \left[
   \frac{1}{S}\sum_{s=1}^{S}
   \frac{\displaystyle\sum_{k\in K_s}\sum_{n=0}^{B_a-1}
   w_n\left(E_{sn}^{\mathrm{NeSK}}(k)
   -E_{s,b_{\min}+n}^{\mathrm{ref}}(k)\right)^2}
   {\displaystyle |K_s|\sum_{n=0}^{B_a-1}w_n}
   \right]^{1/2}.

Here :math:`K_s` contains the selected :math:`\mathbf k` points of structure
:math:`s`, :math:`w_n` is set by :ref:`band_weight <kw_nesk_band_weight>`,
and :math:`B_a` is the number of active bands.
Each structure contributes equally after averaging over its own
:math:`\mathbf k` points and band weights.
With :ref:`band_curriculum <kw_nesk_band_curriculum>` enabled,
:math:`B_a` increases during training until it reaches :math:`B`.
Full-set evaluations use all selected bands and all supplied
:math:`\mathbf k` points.

The optimized data loss is

.. math::

   L = L_{\mathrm{band}} +
   \lambda_{\mathrm{disp}} L_{\mathrm{disp}}.

The optional dispersion term compares finite differences of band energies
between pairs of :math:`\mathbf k` points, normalized by their Cartesian
separation. Its definition and locality weighting are given under
:ref:`dispersion <kw_nesk_dispersion>`.
:math:`L_{\mathrm{band}}` and :math:`L` are in eV,
:math:`L_{\mathrm{disp}}` is in eV Angstrom, and
:math:`\lambda_{\mathrm{disp}}` is in inverse Angstrom.

AdamW updates the model parameters using gradients of this loss.
:ref:`weight_decay <kw_nesk_weight_decay>` controls a separate decoupled
parameter decay.
The learning rate is controlled by :ref:`learning_rate <kw_nesk_learning_rate>`
and :ref:`lr_scheduler <kw_nesk_lr_scheduler>`.
See :ref:`loss.out <nesk_loss_out>` for the quantities reported during training.
