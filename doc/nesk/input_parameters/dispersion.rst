.. _kw_nesk_dispersion:
.. index::
   single: dispersion (keyword in nesk.in)

``dispersion``
==============

This keyword adds a band-dispersion term to the training loss.

Syntax
------

::

  dispersion <weight> <sigma>

Parameters
----------

``<weight>`` is a finite non-negative coefficient in :math:`\mathrm{angstrom}^{-1}`.
A value of 0 disables the dispersion term.
``<sigma>`` is a positive k-space width in :math:`\mathrm{angstrom}^{-1}`, or ``inf`` for no locality damping.
The total data loss is

.. math::

   L=\mathrm{RMSE}_\mathrm{band}+w_\mathrm{disp}\,\mathrm{RMSE}_\mathrm{disp}.

For a pair of distinct sampled k-points :math:`a,b`, define the distance :math:`d_{ab}=|\mathbf{k}_b-\mathbf{k}_a|` using Cartesian reciprocal coordinates, including the :math:`2\pi` factor.
The difference is taken directly from the supplied coordinates, without folding by reciprocal-lattice vectors.
For band :math:`n`, the slope error is

.. math::

   \delta_{abn}=\frac{(E_{bn}-E_{an})-(E^{\mathrm{ref}}_{bn}-E^{\mathrm{ref}}_{an})}{d_{ab}}.

For each structure, the dispersion mean squared error is

.. math::

   D=\frac{\sum_{a<b,n} w_n d_{ab}^2 f_{ab}\delta_{abn}^2}{\sum_{a<b,n} w_n d_{ab}^2 f_{ab}},
   \qquad f_{ab}=\exp(-d_{ab}^2/\sigma^2).

Here :math:`w_n` is the :ref:`band weight <kw_nesk_band_weight>`; :math:`f_{ab}=1` for ``sigma inf``.
The dispersion RMSE is the square root of the mean of :math:`D` over the structures in the batch, and has units of eV angstrom.

Default
-------

``dispersion 0 inf``

Examples
--------

::

  dispersion 0.1 0.5

Notes
-----

The term uses pairs within each sampled k-point batch.
A structure with fewer than two sampled k-points contributes zero dispersion error.
With two or more sampled k-points, at least one distinct pair must retain nonzero weight; otherwise the program reports an error.
Choose :ref:`batch <kw_nesk_batch>` and ``sigma`` accordingly.
