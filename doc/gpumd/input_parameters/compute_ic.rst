.. _kw_compute_ic:
.. index::
   single: compute_ic (keyword in run.in)

``compute_ic``
===================

Estimate the ionic conductivity (:term:`IC`) of one atom type from its self mean-square displacement (:term:`MSD`) using the Nernst–Einstein relation.

Syntax
------

::

  compute_ic <sample_interval> <Nc> <type_index> <charge>

Parameters
----------

* ``sample_interval`` gives the positive number of MD steps between position samples.
* ``Nc`` sets the number of correlation points, from 1 to the number of samples in the run.
* ``type_index`` selects a populated type by its zero-based index in the active type list printed at initialization.
* ``charge`` gives the ionic charge :math:`z_s` in units of the elementary charge :math:`e`.

Use a fixed time step and a positive reference temperature.
For NVE production, first run a thermostat at the desired temperature in the same execution.

.. _ic_out:

Output
------

.. index::
   single: ic.out (output file)

Each run appends ``Nc`` rows to ``ic.out``.
Column 1 gives correlation time in ps, starting at zero and increasing by the sampling interval.
Columns 2–4 give the Nernst–Einstein ionic conductivities along :math:`x,y,z` in mS/cm.

Examples
--------

Sample singly charged ions of type 0 every five steps for 200 correlation points::

  compute_ic 5 200 0 1

Notes
-----

For :math:`N_s` ions of type :math:`s`, each with charge :math:`z_s e`, the output in direction :math:`\alpha` is

.. math::

   \sigma_{s,\alpha\alpha}^{\rm NE}(t)
   =\frac{N_s(z_s e)^2}{2Vk_{\rm B}T}\frac{d}{dt}
   \left[\frac{1}{N_s}\sum_{i\in s}
   \left\langle [r_i^{\alpha}(t)-r_i^{\alpha}(0)]^2\right\rangle\right],

where :math:`V` is the initial cell volume for the run, :math:`T` is the reference temperature, and unwrapped positions are used.
In the diffusive regime, this approaches :math:`N_s(z_s e)^2D_{s,\alpha}/(Vk_{\rm B}T)`, where :math:`D_{s,\alpha}` is the directional self-diffusion coefficient.
Displacement correlations between different ions are omitted, so this estimate generally differs from the collective ionic conductivity.
