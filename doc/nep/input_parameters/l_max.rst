.. _kw_l_max:
.. index::
   single: l_max (keyword in nep.in)

``l_max``
=============

This keyword selects the angular descriptors [Fan2022b]_.

Syntax
------

::

  l_max <l_max_3b> {<has_q_222> <has_q_1111> <has_q_112> <has_q_123> <has_q_233> <has_q_134>}

Parameters
----------

``l_max_3b`` sets the maximum angular order for three-body descriptors and ranges from 2 to 8.
The optional switches (0 or 1) enable the invariants in the order shown under Syntax.
Set ``l_max_3b`` to at least 3 for ``q123`` or ``q233`` and at least 4 for ``q134``.
``q1111`` is a five-body invariant. The other five are four-body invariants.
The default is ``l_max 4 1``. All remaining switches default to 0.

Output
------

None.

Examples
--------

Enable ``q222`` and ``q123`` with angular order 3::

  l_max 3 1 0 0 1

Notes
-----

Leave ``has_q_1111`` off for new models because the three-body descriptors determine this invariant.

.. _nep_model_dimensions:

Descriptor dimension
^^^^^^^^^^^^^^^^^^^^

With :ref:`n_max <kw_n_max>` values :math:`n_\mathrm{R}` and :math:`n_\mathrm{A}`, angular order :math:`l` and :math:`k` enabled switches, the number of structural components is

.. math::

   N_\mathrm{des} = (n_\mathrm{R}+1) + (n_\mathrm{A}+1)(l+k).

The angular part :math:`(n_\mathrm{A}+1)(l+k)` must not exceed 90.
For example, ``n_max 6 6`` and ``l_max 4 1`` give :math:`7 + 7(4+1) = 42` components.
