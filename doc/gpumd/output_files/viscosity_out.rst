.. _viscosity_out:
.. index::
   single: viscosity.out (output file)

``viscosity.out``
=================

:ref:`compute_viscosity <kw_compute_viscosity>` appends a ``#`` header and ``correlation_steps`` rows per run.

File format
-----------

Column 1 gives correlation time in ps, starting at zero.
Both nine-column sets use the order ``xx yy zz xy xz yz yx zx zy``.

* Columns 2–10 give :math:`C_{\alpha\beta}(t)=\langle S_{\alpha\beta}(0)S_{\alpha\beta}(t)\rangle` in eV².
* Columns 11–19 give the running integrals :math:`\eta_{\alpha\beta}(t)` in Pa s.

The volume-integrated pressure tensor includes the kinetic term and the per-atom virial :math:`W_i`.
Subtract its sampled mean to obtain the fluctuations.

.. math::

   Q_{\alpha\beta} &= \sum_i (m_i v_{i\alpha}v_{i\beta}+W_{i,\alpha\beta}),\\
   S_{\alpha\beta} &= Q_{\alpha\beta}-\overline{Q}_{\alpha\beta},
   \qquad
   \eta_{\alpha\beta}(t)=\frac{1}{k_{\rm B}TV}\int_0^t C_{\alpha\beta}(t')\,dt'.

Here :math:`T` is the reference temperature and :math:`V` the cell volume at the end of the run.
For an isotropic fluid, the shear, longitudinal and bulk viscosities are

.. math::

   \eta_{\rm S}=\frac{\eta_{xy}+\eta_{xz}+\eta_{yz}}{3},\quad
   \eta_{\rm L}=\frac{\eta_{xx}+\eta_{yy}+\eta_{zz}}{3},\quad
   \eta_{\rm B}=\eta_{\rm L}-\frac{4}{3}\eta_{\rm S}.
