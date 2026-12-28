.. _xrd_out:
.. index::
   single: xrd.out (output file)

``xrd.out``
===========

:ref:`compute_xrd <kw_compute_xrd>` appends one block per sample. The first
line begins with ``# step`` and records the run-local step, number of
reciprocal points, number of sampled atoms, wavelength in Å, LP flag and
the three mesh spacings in Å⁻¹. A column header follows. When reading this
file, use the reported number of points to identify an incomplete block
if a run was interrupted while writing.

.. code-block:: none

   # h k l two_theta_deg intensity

The integers ``h k l`` index the sampling mesh and need not be crystal Miller indices.
For spacings :math:`(g_x,g_y,g_z)` in cycles per Å, the sampled vector is
:math:`\mathbf g=(h g_x,k g_y,l g_z)`.
The scattering angle ``two_theta_deg`` is :math:`2\theta` in degrees, strictly between 0° and 180°.

The ``intensity`` column gives the intensity per sampled atom,

.. math::

   I(\mathbf g) = \frac{L_P(\theta)}{N_{\mathrm{sel}}}
   \left|\sum_{j=1}^{N_{\mathrm{sel}}} f_j(s)
   \exp(2\pi i\,\mathbf g\cdot\mathbf r_j)\right|^2.

Here :math:`N_{\mathrm{sel}}` counts the sampled atoms, :math:`\mathbf r_j` is the position in Å
and :math:`f_j` is the atomic form factor at :math:`s=\sin\theta/\lambda=|\mathbf g|/2`.
With ``lp 1``, :math:`L_P=(1+\cos^2(2\theta))/(\cos\theta\,\sin^2\theta)`.
With ``lp 0``, :math:`L_P=1`.

To form a powder pattern, sum the intensities in bins of :math:`2\theta`.
