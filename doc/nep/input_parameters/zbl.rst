.. _kw_zbl:
.. index::
   single: zbl (keyword in nep.in)

``zbl``
===========

This keyword adds the universal :term:`ZBL` potential [Ziegler1985]_ to the :term:`NEP` energy at short distances.
This is useful, for example, for models to be used in simulations of ion irradiation or extreme compression, when the interatomic distances can become very short.

Syntax
------

::

  zbl <cutoff>

Parameters
----------

Here, ``<cutoff>`` is a real number that specifies the "outer" cutoff :math:`r_\mathrm{c}^\mathrm{ZBL-outer}`, beyond which the :term:`ZBL` potential is zero.
The "inner" cutoff, below which the :term:`ZBL` contribution is applied in full, is fixed to half of the outer cutoff, :math:`r_\mathrm{c}^\mathrm{ZBL-inner} = r_\mathrm{c}^\mathrm{ZBL-outer} /2`, which we have empirically found to be a reasonable choice.
Between the inner and outer cutoffs, the :term:`ZBL` contribution is smoothly switched off.

When this keyword is absent, the :term:`ZBL` potential will not be enabled and the value of :math:`r_\mathrm{c}^\mathrm{ZBL-outer}` is irrelevant.

The ``nep_dipole`` and ``nep_polarizability`` models reject this keyword and
:ref:`use_typewise_cutoff_zbl <kw_use_typewise_cutoff_zbl>`.

NEP-spin supports universal ZBL but not flexible ZBL. With ZBL enabled,
remove ``zbl.in`` when training with ``model nep_spin``.
ZBL contributes to energy, force, and virial, but not magnetic force or torque.

Permissible values are 1 Å :math:`\leq r_\mathrm{c}^\mathrm{ZBL-outer} \leq` 4 Å.

Only ordinary NEP (``model nep``, including its default selection) supports
flexible ZBL parameters. To use them, enable this keyword
and provide a ``zbl.in`` file in the working directory; the ``<cutoff>``
parameter is still needed but will not be used. Other models reject flexible
ZBL. Without this keyword, a ``zbl.in`` file is ignored. In prediction mode,
ZBL parameters are read from ``nep.txt`` rather than ``zbl.in``.
For a :math:`n`-species system, there should be :math:`n(n+1)/2` lines in the `zbl.in` files.
Each line represents a unique pair of species.
Counting from 1, the order of the lines is 1-1, 1-2, ..., 1-:math:`n`, 2-2, 2-3, ..., 2-:math:`n`, :math:`n`-:math:`n`.
For each pair of species, there are 10 parameters to be listed from left to right: the first two are the inner and outer cutoff radii, respectively; the next 8 are the parameters :math:`a_1` to :math:`a_8` in the ZBL function :math:`\phi(x)=a_1e^{-a_2x}+a_3e^{-a_4x}+a_5e^{-a_6x}+a_7e^{-a_8x}`.

Output
------

None.

Examples
--------

::

  zbl 2.5

Notes
-----

During training, the effective outer ZBL cutoff for each pair of elements must not exceed the pair's :ref:`angular cutoff <kw_cutoff>`.
This check uses the reduced cutoff for :ref:`use_typewise_cutoff_zbl <kw_use_typewise_cutoff_zbl>` or the outer cutoff in ``zbl.in`` for flexible ZBL.

Flexible ZBL supports up to 10 elements and requires :math:`0 \leq r_\mathrm{inner} < r_\mathrm{outer}` for each pair.
