.. _sro_out:
.. index::
   single: sro.out (output file)

``sro.out``
===========

This file contains the multi-shell Warren-Cowley short-range order parameters.
It is generated when invoking the :ref:`compute_sro keyword <kw_compute_sro>`.

File format
-----------
The data in this file are organized as follows:

* column 1: :term:`MD` step
* column 2: radial shell index (:math:`1, 2, \dots, M`)
* column 3 and more: Warren-Cowley short-range order parameters :math:`\alpha_{ab}^{(s)}` for all ordered element pairs ``A-B``, including same-element pairs.

At the start of each run, two ``#`` header lines are written:

.. code-block:: none

   # cutoffs <rc_1> [<rc_2> ...]
   # step shell <A-A> <A-B> ...

The first header line records the outer radial cutoffs (in Å) of shells :math:`1, 2, \dots, M`, so shell :math:`s` covers :math:`(r_{s-1}, r_s]` with :math:`r_0 = 0`.
The second header line lists all ordered pairs in runtime atom type order, including types with zero atoms.
Entries involving a type with zero atoms at the sampled step are written as ``nan``.
At each sampled step, one row per radial shell is appended.
The pair counting and normalization are defined under :ref:`compute_sro <kw_compute_sro>`.
