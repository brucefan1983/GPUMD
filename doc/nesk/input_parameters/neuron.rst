.. _kw_nesk_neuron:
.. index::
   single: neuron (keyword in nesk.in)

``neuron``
==========

This keyword sets the hidden-layer sizes of the onsite and hopping neural networks.

Syntax
------

::

  neuron <onsite_neurons> <hopping_neurons>

Parameters
----------

Both values must be positive integers.
NeSK uses one onsite network per element and one hopping network per element pair.

Default
-------

``neuron 30 30``

Examples
--------

::

  neuron 40 30

Notes
-----

None.
