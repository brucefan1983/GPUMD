.. _kw_nesk_band_curriculum:
.. index::
   single: band_curriculum (keyword in nesk.in)

``band_curriculum``
===================

This keyword gradually increases the number of bands included in the training loss.

Syntax
------

::

  band_curriculum <epochs_per_band>

Parameters
----------

``<epochs_per_band>`` is a non-negative integer.
A value of 0 uses the full selected band window from the first epoch.
For a positive value :math:`C`, epoch :math:`e` uses the lowest

.. math::

   B_\mathrm{active}(e)=\min\left(B,1+\left\lfloor\frac{e-1}{C}\right\rfloor\right)

bands, where :math:`B` is the number selected by :ref:`band_range <kw_nesk_band_range>` and epochs are numbered from 1.
The active bands retain their :ref:`band_weight <kw_nesk_band_weight>` values.

Default
-------

``band_curriculum 1``

Examples
--------

::

  band_curriculum 0

Notes
-----

For :math:`C>0`, the plateau scheduler begins monitoring after epoch :math:`BC`.
The optional test set and final band outputs always use all :math:`B` selected bands.
Curriculum settings do not affect prediction with a saved model.
