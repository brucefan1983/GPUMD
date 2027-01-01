``dos.out`` and ``mvac.out``
============================

For each selection, :ref:`compute_dos <kw_compute_dos>` appends one block to each file, without headers or separators.
For group ID ``-1``, blocks follow ascending group ID from 0.

.. _dos_out:

``dos.out``
-----------

.. index::
   single: dos.out (output file)

Each block contains ``num_dos_points`` rows.

* Column 1 gives angular frequency :math:`\omega` in rad/ps, from ``omega_max / num_dos_points`` to ``omega_max`` in equal steps.
* Columns 2–4 give the phonon density of states :math:`g_x,g_y,g_z` in THz⁻¹.

Integrate over ordinary frequency :math:`f=\omega/(2\pi)` in THz.
For :math:`N` selected atoms and sampling time :math:`\delta t` in ps, the full positive-frequency spectrum satisfies

.. math::

   \int_0^{1/(2\delta t)}(g_x+g_y+g_z)\,df = 3N.

The numerical integral can differ because of the finite grid, the omitted zero-frequency point or a lower ``omega_max``.

.. _mvac_out:

``mvac.out``
------------

.. index::
   single: mvac.out (output file)

Each block contains ``Nc`` rows.
Column 1 gives correlation time in ps, starting at zero and increasing by the velocity sampling time.
Columns 2–4 give the dimensionless mass-weighted velocity autocorrelations along :math:`x,y,z`.
Each component is divided by its own zero-time value for the selected atoms.
