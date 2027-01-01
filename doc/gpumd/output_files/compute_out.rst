.. _compute_out:
.. index::
   single: compute.out (output file)

``compute.out``
===============

The :ref:`compute <kw_compute>` command appends one row per output interval.

File format
-----------

Each row averages group sums over the samples in a complete block.
The group temperature is :math:`2\langle E_{\rm k}\rangle/(f_{\rm group}k_{\rm B})`.
The number of free velocity components :math:`f_{\rm group}` excludes components prescribed by ``fix`` or ``move``.
Groups with no free components report zero temperature.

For :math:`M` groups, each component occupies :math:`M` consecutive columns in ascending group ID.
The selected quantities appear in this fixed order:

* ``temperature`` — group temperatures in K.
* ``potential`` — group potential energies in eV.
* ``force`` — group forces in eV/Å, ordered ``x y z``.
* ``virial`` — group virials in eV, ordered ``xx xy xz yx yy yz zx zy zz``.
* ``jp`` and ``jk`` — potential and convective heat currents in eV\ :sup:`3/2` amu\ :sup:`-1/2`, each ordered ``x y z``.
* ``momentum`` — group momenta in amu\ :sup:`1/2` eV\ :sup:`1/2`, ordered ``x y z``.

Only ``temperature`` adds columns for the cumulative energy change of each local heat bath in eV, in input order.
These are end-of-block values.
For a :ref:`source and sink <kw_ensemble_heat>`, these are the last two columns.
Without local heat baths, the last two columns remain zero.
Fit their slopes against elapsed time in the steady state.
A bath supplying energy has a negative slope and a bath removing energy has a positive slope.
For two baths, estimate the total transfer rate as half the difference between the sink and source slopes.
