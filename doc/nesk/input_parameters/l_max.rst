.. _kw_nesk_l_max:
.. index::
   single: l_max (keyword in nesk.in)

``l_max``
=========

This keyword sets the maximum angular order of the three-body descriptors.

Syntax
------

::

  l_max <l_max>

Parameters
----------

``<l_max>`` is an integer from 1 to 8.
Angular orders :math:`l=1,\ldots,l_\mathrm{max}` are included for each angular radial order.
Together with :ref:`n_max <kw_nesk_n_max>`, it must satisfy

.. math::

   (n_\mathrm{max}^\mathrm{A}+1)l_\mathrm{max} \leq 90.

Default
-------

``l_max 4``

Examples
--------

::

  l_max 6

Notes
-----

None.
