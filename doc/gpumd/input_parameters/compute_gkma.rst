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

* ``sample_interval`` is the positive number of MD steps between heat current samples.
  Use a fixed :ref:`time step <kw_time_step>`.
* ``first_mode`` and ``last_mode`` select an inclusive range in :ref:`eigenvector.in <eigenvector_in>`, counting from 1.
* Use ``bin_size <size>`` for a fixed number of consecutive modes per bin, or ``f_bin_size <size>`` for a frequency width in THz.
* By default all atoms participate. ``atom_range`` selects an inclusive range of type indices, counting from 0.
  For :math:`N` participating atoms, select modes from 1 to :math:`3N`.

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

.. index::
   single: eigenvector.in
   single: eigenvector.out

.. _eigenvector_in:

``eigenvector.in``
^^^^^^^^^^^^^^^^^^

For all-atom analysis, use the full MD cell as the basis for :ref:`compute_phonon <kw_compute_phonon>` with the same potential.
If ``model.xyz`` contains the full cell, start ``run.in`` with ``replicate 1 1 1``.
Put ``0 0 0 G`` in :ref:`kpoints.in <kpoints_in>`. After the phonon calculation, copy the modes for GKMA or :ref:`HNEMA <kw_compute_hnema>`::

   cp eigenvector.out eigenvector.in

Match the MD atom order and masses. With ``atom_range``, include only the selected atoms in their original order.
For :math:`N` participating atoms, store all :math:`3N` modes as native 32-bit floating-point values without headers or record markers:

1. Write the :math:`3N` eigenvalues :math:`\omega_n^2` in ascending order in ps\ :sup:`-2`.
   Positive eigenvalues give :math:`f_n=\sqrt{\omega_n^2}/(2\pi)` in THz. Negative values give imaginary frequencies.
2. For each mode, write all :math:`N` components along :math:`x`, then all along :math:`y`, then all along :math:`z`.
   Use the orthonormal eigenvectors of the mass-weighted dynamical matrix without additional mass factors.

The file size is :math:`4(3N+9N^2)` bytes.

.. _modal_current:

Modal heat current
^^^^^^^^^^^^^^^^^^

For mode :math:`n`, the scalar mode velocity and potential heat current are

.. math::

   \dot X_n = \sum_i \sqrt{m_i}\,\boldsymbol e_{i,n}\cdot\boldsymbol v_i,
   \qquad
   \boldsymbol J_n = \dot X_n \sum_i
   \frac{\mathbf W_i\cdot\boldsymbol e_{i,n}}{\sqrt{m_i}}.

Here :math:`\boldsymbol e_{i,n}` is the part of the mass-weighted eigenvector for atom :math:`i`,
with mass :math:`m_i`, velocity :math:`\boldsymbol v_i` and virial :math:`\mathbf W_i`.
The in-plane and out-of-plane currents use the same :math:`\dot X_n`, projected from all three velocity components.

For ``f_bin_size`` of width :math:`\Delta f`, the bin index is :math:`\lfloor\sqrt{|\omega^2|}/(2\pi\Delta f)\rfloor`.
The output spans the lowest through highest occupied bins, including empty bins between them.
