.. _thermo_out:
.. index::
   single: thermo.out (output file)

``thermo.out``
==============

This file contains the global thermodynamic quantities sampled at a given frequency.
The frequency of the output is controlled via the :ref:`dump_thermo keyword <kw_dump_thermo>`.

Results are appended to the file.

File format
-----------

Comment lines starting with ``#`` record the output settings and column names.
A new header is appended for each run that uses ``dump_thermo``.

The numerical data have 18 columns, each containing the values of a quantity at increasing time points::

  column   1 2 3 4  5  6  7   8   9   10 11 12 13 14 15 16 17 18
  quantity T K U Pxx Pyy Pzz Pyz Pxz Pxy ax ay az bx by bz cx cy cz

* ``T`` is the temperature (in units of K)
* ``K`` is the kinetic energy (in units of eV) of the system
* ``U`` is the potential energy (in units of eV) of the system
* ``Pxx Pyy Pzz Pyz Pxz Pxy`` are pressure tensor components in GPa.
* ``ax ay az bx by bz cx cy cz`` are the Cartesian components of the cell vectors
  :math:`\boldsymbol a,\boldsymbol b,\boldsymbol c` in Å.

Notes
-----

For classical MD, the pressure includes the cell virial :math:`\mathbf W` and the kinetic contribution:

.. math::

   P_{\alpha\beta} = \frac{W_{\alpha\beta} + \sum_i m_i v_{i\alpha}v_{i\beta}}{V}.

Here :math:`V` is the cell volume, :math:`m_i` is the atomic mass and :math:`\boldsymbol v_i` is the velocity.
Diagonal pressures are positive in compression. For tensile-positive Cauchy stress, use :math:`\boldsymbol\sigma=-\mathbf P`.

For path-integral runs, ``T`` is the target temperature. The energy and pressure include virial-estimator contributions.
