.. _dos_out:
.. index::
   single: dos.out (output file)

``dos.out``
===========

:ref:`compute_dos <kw_compute_dos>` appends one block of ``num_dos_points`` rows per selection.
Blocks follow the same group order as :ref:`mvac.out <mvac_out>`, without headers or separators.

File format
-----------

* Column 1 gives angular frequency :math:`\omega` in rad/ps, from ``omega_max / num_dos_points`` to ``omega_max`` in equal steps.
* Columns 2–4 give the phonon density of states :math:`g_x,g_y,g_z` in THz⁻¹.

Integrate over ordinary frequency :math:`f=\omega/(2\pi)` in THz.
For :math:`N` selected atoms and sampling time :math:`\delta t` in ps, the full positive-frequency spectrum satisfies

.. math::

   \int_0^{1/(2\delta t)}(g_x+g_y+g_z)\,df = 3N.

The numerical integral can differ because of the finite grid, the omitted zero-frequency point or a lower ``omega_max``.
