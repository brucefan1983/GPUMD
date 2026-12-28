.. _kw_flip_charge:
.. index::
   single: flip_charge (keyword in nep.in)

``flip_charge``
===================

This keyword controls charge-sign reversal when restarting training.

Syntax
------

::

  flip_charge <flag>

Parameters
----------

For qNEP models, set the flag to ``1`` to reverse the sign of the charge-output weights in the search mean loaded from :ref:`nep.restart <nep_restart>`.
The default is ``0``.

Output
------

None.

Examples
--------

::

  model qnep2
  flip_charge 1

Notes
-----

Specify ``flip_charge`` at most once.
