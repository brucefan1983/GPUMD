.. _kw_nesk_cutoff:
.. index::
   single: cutoff (keyword in nesk.in)

``cutoff``
==========

This keyword sets the radial and angular descriptor cutoffs and the hopping cutoff.

Syntax
------

::

  cutoff <radial_cutoff> <angular_cutoff> <hopping_cutoff>

Parameters
----------

All three cutoffs are positive finite distances in angstroms.
Neither the angular cutoff nor the hopping cutoff may exceed the radial descriptor cutoff.
The first two cutoffs define the atomic environments used by the descriptors.
All bonds within the hopping cutoff, including those to periodic images, contribute to the Hamiltonian.

Default
-------

``cutoff 5 4 5``

Examples
--------

::

  cutoff 6 4 5

Notes
-----

None.
