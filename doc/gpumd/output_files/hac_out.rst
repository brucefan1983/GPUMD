.. _hac_out:
.. index::
   single: hac.out (output file)

``hac.out``
===========

:ref:`compute_hac <kw_compute_hac>` appends the heat current autocorrelation (:term:`HAC`) and running thermal conductivity (:term:`RTC`).

File format
-----------

* Column 1 gives the midpoint of the output interval in ps.
  With ``output_interval`` set to 1, the zero-lag row is labeled with half the sampling interval.
* Columns 2–6 give HACs :math:`\langle J_\alpha^p(0)J_\alpha^{\rm tot}(t)\rangle` in eV³/amu.
* Columns 7–11 give the corresponding RTCs in W/(m K).

Both sets use the order :math:`x_{\rm in},x_{\rm out},y_{\rm in},y_{\rm out},z_{\rm tot}`.
Here ``in`` and ``out`` denote in-plane (:math:`x,y`) and out-of-plane (:math:`z`) velocity contributions to the potential heat current [Fan2017]_ [Fan2019]_.
Add columns 2 and 3 for the full :math:`x` HAC and 4 and 5 for :math:`y`.
For the corresponding RTCs add 7 and 8, or 9 and 10.
