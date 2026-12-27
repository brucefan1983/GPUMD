.. _hac_out:
.. index::
   single: hac.out (output file)

``hac.out``
===========

The :ref:`compute_hac <kw_compute_hac>` command appends the heat current autocorrelation (:term:`HAC`) and running thermal conductivity (:term:`RTC`).

File format
-----------

Each row is labeled with the midpoint of its output interval.
With ``output_interval`` set to 1, the first row contains the zero-lag data and is labeled with half the sampling interval.

The columns are:

* column 1: correlation time (in units of ps)
* column 2: :math:`\langle J_x^{\text{in}}(0)J_x^{\text{tot}}(t)\rangle` (in units of eV\ :math:`^3`/amu)
* column 3: :math:`\langle J_x^{\text{out}}(0)J_x^{\text{tot}}(t)\rangle` (in units of eV\ :math:`^3`/amu)
* column 4: :math:`\langle J_y^{\text{in}}(0)J_y^{\text{tot}}(t)\rangle` (in units of eV\ :math:`^3`/amu)
* column 5: :math:`\langle J_y^{\text{out}}(0)J_y^{\text{tot}}(t)\rangle` (in units of eV\ :math:`^3`/amu)
* column 6: :math:`\langle J_z^{\text{tot}}(0)J_z^{\text{tot}}(t)\rangle` (in units of eV\ :math:`^3`/amu)
* column 7: :math:`\kappa_x^{\text{in}}(t)` (in units of W/mK)
* column 8: :math:`\kappa_x^{\text{out}}(t)` (in units of W/mK)
* column 9: :math:`\kappa_y^{\text{in}}(t)` (in units of W/mK)
* column 10: :math:`\kappa_y^{\text{out}}(t)` (in units of W/mK)
* column 11: :math:`\kappa_z^{\text{tot}}(t)` (in units of W/mK)

Here ``tot`` denotes the full potential current in the given direction.
The ``in`` and ``out`` terms use the in-plane (:math:`x,y`) and out-of-plane (:math:`z`) velocity components [Fan2017]_ [Fan2019]_.
To recover the full HAC, add columns 2 and 3 for :math:`x`, or 4 and 5 for :math:`y`.
For the corresponding RTC, add columns 7 and 8, or 9 and 10.
Columns 6 and 11 already give the full :math:`z` components.
