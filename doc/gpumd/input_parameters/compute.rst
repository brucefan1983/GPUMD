.. _kw_compute:
.. index::
   single: compute (keyword in run.in)

``compute``
===============

Compute time averages of selected quantities for each atom group.

Syntax
------

::

  compute <grouping_method> <sample_interval> <output_interval> {<quantity>}

Parameters
----------

* ``grouping_method`` selects a grouping method in :ref:`model.xyz <model_xyz>`, counting from 0.
* ``sample_interval`` is the positive number of MD steps between samples.
* ``output_interval`` is the positive number of samples per output row.
  An incomplete final block is discarded.
* List one or more quantities in any order: ``temperature``, ``potential``, ``force``, ``virial``,
  ``jp`` (potential heat current), ``jk`` (convective heat current) or ``momentum``.

Output
------

The results are appended to :ref:`compute.out <compute_out>`.

Examples
--------

Sample group temperatures every 100 steps and write a ten-sample average every 1000 steps::

  compute 0 100 10 temperature

Record both parts of the heat current every 10 steps without time averaging::

  compute 0 10 1 jp jk

Notes
-----

For each group, the ``jp`` and ``jk`` heat currents are [Fan2015]_ [Gabourie2021]_

.. math::

   \boldsymbol J^{\rm pot} = \sum_i \mathbf W_i \cdot \boldsymbol v_i,
   \qquad
   \boldsymbol J^{\rm conv} = \sum_i \left(U_i + \tfrac12 m_i |\boldsymbol v_i|^2\right)\boldsymbol v_i.

Here :math:`\mathbf W_i` is the :ref:`per-atom virial <per_atom_virial>`, :math:`U_i` the site energy,
:math:`m_i` the mass and :math:`\boldsymbol v_i` the velocity.
Add both vectors to obtain the total heat current. Divide by the volume to obtain the heat flux.
