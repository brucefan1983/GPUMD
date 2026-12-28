.. _kw_neuron:
.. index::
   single: neuron (keyword in nep.in)

``neuron``
==============

This keyword sets the number of neurons in the hidden layer of the :term:`NN`.

Syntax
------

::

  neuron <number_of_neurons>

Parameters
----------

The single hidden layer has 1 to 120 neurons per element (default 30).

Output
------

None.

Examples
--------

::

  neuron 30

Notes
-----

For the standard NEP4 energy model [Song2024]_, the number of trainable network parameters is
:math:`(N_\mathrm{des}+2)N_\mathrm{neu}N_\mathrm{typ}+1`, where :math:`N_\mathrm{des}` is the :ref:`descriptor dimension <nep_model_dimensions>`, :math:`N_\mathrm{neu}` is the number of neurons and :math:`N_\mathrm{typ}` is the number of elements.
