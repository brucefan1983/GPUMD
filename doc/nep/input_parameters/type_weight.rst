.. _kw_type_weight:
.. index::
   single: type_weight (keyword in nep.in)

``type_weight``
===================

This keyword allows one to specify different weights for different chemical species.
These weights are employed in the calculation of the force term in the loss function.
Different weights for different species can be useful if the number of atoms per species are very different, e.g., for a few impurity atoms embedded in a host.

Syntax
------

::

  type_weight [<weight>]

Parameters
----------

Here, ``[<weight>]`` must be a list of :math:`N_\mathrm{typ}` non-negative real numbers representing the relative force weights for the different atomic species.
By default all species carry the same weight (``1.0``).

Output
------

None.

Examples
--------

For a model with two species, in the order declared by ``type``::

  type_weight 1.0 2.0

Notes
-----

Weights for individual atoms can be given with the optional property ``force_weight`` in :ref:`train.xyz <train_test_xyz>`.
