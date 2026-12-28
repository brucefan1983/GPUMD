.. _shc_out:
.. index::
   single: shc.out (output file)

``shc.out``
===========

Each run of :ref:`compute_shc <kw_compute_shc>` appends a comment header and one data block per selected group.
For ``group_id`` of ``-1``, blocks follow ascending group ID starting at 1.

File format
-----------

Each block has three columns. Add columns 2 and 3 to combine in-plane (:math:`x,y`) and out-of-plane (:math:`z`) velocity contributions [Fan2017]_.

* The first ``2*Nc-1`` rows give the correlation time in ps, from negative to positive, and the two components of the Hann-windowed correlation :math:`K(t)` in Å eV/ps.
* In the next ``num_omega`` rows, ``omega_THz`` gives the angular frequency :math:`\omega` in rad/ps.
  Columns 2 and 3 give the two components of the spectral heat current :math:`J_q(\omega)` in Å eV/ps/THz.
  The spectrum includes the factor of two for positive frequencies [Fan2019]_.
  Integrate over ordinary frequency :math:`f=\omega/(2\pi)` in THz.

For a region of volume :math:`V`, convert the potential heat current spectrum to conductance per unit area (NEMD) or conductivity (HNEMD):

.. math::

   G(\omega)=\frac{J_q(\omega)}{V\Delta T},
   \qquad
   \kappa(\omega)=\frac{J_q(\omega)}{VT F_{\rm e}}.

For NEMD, use the volume of the sampled region and the full source-to-sink temperature difference :math:`\Delta T`.
For HNEMD, use the temperature :math:`T` and the magnitude :math:`F_{\rm e}` of a positive single-axis field.
With :math:`V` in Å³, temperatures in K and :math:`F_{\rm e}` in Å\ :sup:`-1`,
multiply the two results by :math:`1.60218\times10^{13}` and :math:`1.60218\times10^3`, respectively,
to obtain W/(m² K THz) and W/(m K THz).
