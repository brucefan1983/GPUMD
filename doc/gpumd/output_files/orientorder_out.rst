.. _orientorder_out:
.. index::
   single: orientorder.out (output file)

``orientorder.out``
====================

:ref:`compute_orientorder <kw_compute_orientorder>` appends a block at each sampled step.

File format
-----------

Each block starts with ``step = <step>`` and a line of column names, followed by one row per atom.
The columns give :math:`q_l`, then optionally :math:`w_l` and :math:`\hat{w}_l`, each in the requested degree order.
For degrees 4 and 6 with both optional invariants the header is ``ql4 ql6 wl4 wl6 wlhat4 wlhat6``.
