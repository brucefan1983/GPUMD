.. _kw_compute_gkma:
.. _green_kubo_modal_analysis:
.. index::
   single: compute_gkma (keyword in run.in)
   single: Green-Kubo modal analysis

``compute_gkma``
====================

Compute modal heat currents for Green-Kubo modal analysis (GKMA) [Lv2016]_ [Gabourie2021]_.

Syntax
------

.. code::

   compute_gkma <sample_interval> <first_mode> <last_mode> <bin_option> <size> [atom_range <first_type> <last_type>]

Parameters
----------

* ``sample_interval`` is the number of MD steps between heat current samples.
* ``first_mode`` and ``last_mode`` select an inclusive range in :ref:`eigenvector.in <eigenvector_in>`, counting from 1.
* Use ``bin_size <size>`` for a fixed number of consecutive modes per bin, or ``f_bin_size <size>`` for a frequency width in THz.
* By default all atoms participate. ``atom_range`` selects an inclusive range of type indices, counting from 0.
  Match the eigenvectors to the participating atoms in input order.

Output
------

The results are written to :ref:`heatmode.out <heatmode_out>`.

Examples
--------

Group modes 1 through 27216 into 1 THz bins and sample every 10 steps::

   compute_gkma 10 1 27216 f_bin_size 1.0

To output each mode separately, use::

   compute_gkma 10 1 27216 bin_size 1

Notes
-----

.. _modal_current:

For mode :math:`n`, the scalar mode velocity and potential heat current are

.. math::

   \dot X_n = \sum_i \sqrt{m_i}\,\boldsymbol e_{i,n}\cdot\boldsymbol v_i,
   \qquad
   \boldsymbol J_n = \dot X_n \sum_i
   \frac{\mathbf W_i\cdot\boldsymbol e_{i,n}}{\sqrt{m_i}}.

Here :math:`\boldsymbol e_{i,n}` is the part of the mass-weighted eigenvector for atom :math:`i`,
with mass :math:`m_i`, velocity :math:`\boldsymbol v_i` and virial :math:`\mathbf W_i`.
The in-plane and out-of-plane currents use the same :math:`\dot X_n`, projected from all three velocity components.

Choose one modal analysis per run, either ``compute_gkma`` or ``compute_hnema``.
Selecting fewer modes reduces eigenvector storage. Larger bins reduce the output file size.
