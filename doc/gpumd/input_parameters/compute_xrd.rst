.. _kw_compute_xrd:
.. index::
   single: compute_xrd (keyword in run.in)

``compute_xrd``
===================

Calculate kinematic X-ray diffraction intensities on a reciprocal-space grid [Coleman2013]_.

Syntax
------

.. code-block:: none

   compute_xrd <interval> <wavelength> [options]

Parameters
----------

Use an axis-aligned orthogonal box, a positive wavelength in Å and an integer sampling interval in MD steps from 1 to the run length.

* ``two_theta <min> <max>`` sets the scattering-angle range in degrees
  (default 1 to 179). The input must satisfy
  :math:`0^\circ \le (2\theta)_{\min} < (2\theta)_{\max} \le 180^\circ`.
  GPUMD omits the forward- and backscattering points at 0° and 180° for
  both settings of ``lp``.
* ``lp <0|1>`` disables or enables the Lorentz–polarization correction (default 1).
* ``group <method> <id>`` samples a selected atom group (default all atoms).
* ``scale <sx> <sy> <sz>`` multiplies the inverse box lengths by positive
  dimensionless factors (default 1 along each axis). A nonperiodic axis uses
  the mean inverse box length over the periodic axes.
* ``spacing <gx> <gy> <gz>`` sets fixed positive grid spacings in Å⁻¹.
  It is mutually exclusive with ``scale`` and required for a fully nonperiodic box.

Output
------

See :ref:`xrd.out <xrd_out>` for the intensity at each mesh point and how to obtain a powder pattern.

Examples
--------

Sample every 1000 steps at a wavelength of 1.5406 Å::

   compute_xrd 1000 1.5406 two_theta 10 100

Notes
-----

Built-in form factors
^^^^^^^^^^^^^^^^^^^^^

Use exact chemical symbols for sampled atoms, from H to Cf.
The neutral-atom form factors cover :math:`0\le s=\sin\theta/\lambda\le 6` Å⁻¹.
If the requested range exceeds this limit, increase the wavelength or reduce the maximum scattering angle.

The coefficients use the fit in [Waasmaier1995]_.
The numbers are taken from the
`XrayDB data archive <https://github.com/xraypy/XrayDB/blob/96911505a105549100d183a6268cb3fdfd6445d3/data_sources/waasmaeir_kirfel.dat>`_,
whose `data license <https://github.com/xraypy/XrayDB/blob/96911505a105549100d183a6268cb3fdfd6445d3/LICENSE>`_
is CC0 1.0.

Sampling conventions
^^^^^^^^^^^^^^^^^^^^

Automatic spacing follows the full box dimensions even when sampling a group.
Explicit spacing stays fixed.
With explicit spacing or noninteger scale factors, the grid can be incommensurate with the periodic box.
In that case, changing an atom's periodic image can change its phase.

For more than ten million candidate mesh points, increase the spacing.
Path-integral runs use bead 0.
