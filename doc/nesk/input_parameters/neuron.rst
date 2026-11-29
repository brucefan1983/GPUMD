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
There is a separate onsite network for each species and a separate hopping environment network for each unordered pair of species.
Each network has one hidden layer.
The two values can be chosen independently.

Default
-------

``neuron 30 30``

Examples
--------

::

  neuron 40 30

Notes
-----

The number of onsite outputs is fixed by :ref:`basis <kw_nesk_basis>`.
The hopping environment network produces one coefficient for each radial descriptor component; these coefficients enter the factorized hopping model described in :ref:`nesk_model`.
