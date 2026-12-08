.. _kw_compute_rdf:
.. index::
   single: compute_rdf (keyword in run.in)

``compute_rdf``
===================

This keyword is used to compute the radial distribution function (:term:`RDF`) for all atoms or pairs of species.
It works for both classical :term:`MD` and :term:`PIMD`.
The number of atoms of each species must remain constant within a :ref:`run <kw_run>`.
This keyword can be used with canonical :ref:`mc <kw_mc>`, but not with ``mc sgc`` or ``mc vcsgc`` in the same run.
It can be used in a subsequent run with fixed composition.

Syntax
------

This keyword is used as follows::

  compute_rdf <cutoff> <num_bins> <interval>

Parameters
----------

This means that the :term:`RDF` calculations will be performed every ``interval`` steps, with ``num_bins`` data points evenly distributed from 0 to ``cutoff`` (in units of Ångstrom) in terms of the distance between atom pairs.

Partial RDFs for all element pairs are computed automatically.

Output
------

The results will be written to the :ref:`rdf.out <rdf_out>` file.

Examples
--------

::

   compute_rdf 8.0 400 1000 # Calculate all RDFs every 1000 MD steps with 400 data up to 8 Angstrom

Notes
-----

Method
^^^^^^

The :term:`RDF` is proportional to the relative probability of finding atomic pairs at a distance around :math:`r` in the system, and to a large extent, reflects the local structural information of the system. It is defined as

.. math::

   g (r) = \frac{V}{N^2}\frac{dN(r, dr)}{4\pi r^2 dr},

where :math:`dN(r,dr)` counts ordered center-neighbor pairs of distinct atoms in the radial interval, :math:`V` is the volume of the system, and :math:`N` is the total number of particles in the system.

Thus each unordered geometric pair contributes twice to the total count.
Self pairs are excluded, while the normalization uses :math:`N^2`.

It is also possible to calculate the :term:`RDF` between different element types. In a system with :math:`N_a` atoms of type :math:`a` and :math:`N_b` atoms of type :math:`b`,  :math:`g_{ab}(r)` and :math:`g_{ba}(r)` are defined as

.. math::

   g_{ab}(r) = g_{ba}(r) = \frac{V}{N_a N_b} \frac{dN_{ab}(r, dr)}{4\pi r^2 dr},

Here, :math:`dN_{ab}` counts ordered pairs with the center of type :math:`a` and the neighbor of type :math:`b`.
For different types, each geometric :math:`a`-:math:`b` pair contributes once to :math:`dN_{ab}` and once to :math:`dN_{ba}`.
For the same type, both directions are included in :math:`dN_{aa}`, and the denominator is :math:`N_a^2`; self pairs remain excluded.

In the discrete histogram, :math:`\Delta r=\mathtt{cutoff}/\mathtt{num\_bins}` and the output radius is the bin center :math:`r_b=(b+1/2)\Delta r`.
Pairs with :math:`b\Delta r < r \le (b+1)\Delta r` enter bin :math:`b`, including the outer cutoff in the last bin.
The normalization uses the shell-volume approximation :math:`4\pi r_b^2\Delta r`.
Each sampled configuration is normalized using its own volume, and the reported RDF is the arithmetic mean over the samples.
