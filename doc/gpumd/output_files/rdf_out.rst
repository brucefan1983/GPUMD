.. _rdf_out:
.. index::
   single: rdf.out (output file)

``rdf.out``
===========

:ref:`compute_rdf <kw_compute_rdf>` appends one header and ``num_bins`` rows of run averages.

File format
-----------

The header starts with ``#radius total`` and lists the type pairs in column order.

#. Radial bin center in Å.
#. Total RDF.
#. The remaining columns give one partial RDF per unordered pair of populated types, including like pairs.
