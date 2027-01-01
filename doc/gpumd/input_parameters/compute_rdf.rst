.. _kw_compute_rdf:
.. index::
   single: compute_rdf (keyword in run.in)

``compute_rdf``
===================

Calculate the total radial distribution function (:term:`RDF`) and partial RDFs for all species pairs.

Syntax
------

::

  compute_rdf <cutoff> <num_bins> <interval>

Parameters
----------

* ``cutoff`` is a positive radius in Å.
  Each periodic box thickness must exceed twice this radius.
* ``num_bins`` sets the number of equal radial bins (21–500).
* ``interval`` gives the MD steps between samples, from 1 to the run length.

Keep species populations fixed during the run.
Path-integral runs use bead 0.

.. _rdf_out:

Output
------

.. index::
   single: rdf.out (output file)

Each run appends a header and ``num_bins`` rows to ``rdf.out``, averaging the individually normalized samples.
The first two columns give the radial bin center in Å and the total RDF.
The remaining columns give one partial RDF per unordered pair of populated types, including like pairs, in header order.

Examples
--------

Sample every 1000 steps using 400 bins up to 8 Å::

   compute_rdf 8.0 400 1000

Notes
-----

For width :math:`\Delta r=\mathtt{cutoff}/\mathtt{num\_bins}`, bin :math:`k` covers :math:`k\Delta r<r\le(k+1)\Delta r` and has center :math:`r_k=(k+1/2)\Delta r`.
For each sample of volume :math:`V`, let :math:`H` count ordered pairs of distinct atoms in the bin and :math:`H_{ab}` count those directed from type :math:`a` to type :math:`b`.

.. math::

   g(r_k)=\frac{VH}{4\pi r_k^2\Delta r\,N^2},
   \qquad
   g_{ab}(r_k)=\frac{VH_{ab}}{4\pi r_k^2\Delta r\,N_aN_b}.

Here :math:`N` is the total atom count and :math:`N_a,N_b` are the type populations.
Each pair contributes twice to :math:`H`.
For unlike types, :math:`g_{ab}=g_{ba}`.
For like types both directions count, with denominator proportional to :math:`N_a^2` even though self pairs are excluded.
