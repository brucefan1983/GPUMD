.. _thermo_out:
.. index::
   single: thermo.out (output file)

``thermo.out``
==============

Each run with :ref:`dump_thermo <kw_dump_thermo>` appends a header and global thermodynamic data.

File format
-----------

Lines beginning with ``#`` give the settings and column names.
Each sample has 18 columns:

* 1 — temperature ``T`` (K).
* 2–3 — total kinetic and potential energy (eV), respectively.
* 4–9 — pressure components ``xx yy zz yz xz xy`` (GPa).
* 10–18 — Cartesian components ``ax ay az bx by bz cx cy cz`` of the cell vectors (Å).

Notes
-----

For classical MD, the pressure includes the cell virial :math:`\mathbf W` and the kinetic contribution:

.. math::

   P_{\alpha\beta} = \frac{W_{\alpha\beta} + \sum_i m_i v_{i\alpha}v_{i\beta}}{V}.

Here :math:`V` is the cell volume, :math:`m_i` is the atomic mass and :math:`\boldsymbol v_i` is the velocity.
Diagonal pressures are positive in compression. For tensile-positive Cauchy stress, use :math:`\boldsymbol\sigma=-\mathbf P`.

For path-integral runs, ``T`` is the target temperature. The energy and pressure include virial-estimator contributions.
