.. _kw_compute_angular_rdf:
.. index::
   single: compute_angular_rdf (keyword in run.in)

``compute_angular_rdf``
===========================

Calculate the angular-dependent radial distribution function (:term:`ARDF`) in classical MD.

Syntax
------

::

  compute_angular_rdf <cutoff> <r_num_bins> <angular_num_bins> <interval> [atom <i> <j> ...]

Parameters
----------

* ``cutoff`` is a positive radius in Å.
  Each periodic box thickness must exceed twice this radius.
* Use 21–500 radial bins from 0 to ``cutoff`` and at least 21 angular bins from :math:`-\pi` to :math:`\pi`.
* ``interval`` gives the MD steps between samples, from 1 to the run length.
* Each ``atom <i> <j>`` adds a partial ARDF from type ``i`` to type ``j``.
  Specify up to six pairs using the zero-based active types printed at initialization.
  Omit these options for the total ARDF alone.

Keep species populations fixed during the run, as for :ref:`compute_rdf <kw_compute_rdf>`.

.. _angular_rdf_out:

Output
------

.. index::
   single: angular_rdf.out (output file)

Each run appends a header and ``r_num_bins * angular_num_bins`` rows to ``angular_rdf.out``, averaging the individually normalized samples.
Rows are ordered by radius, then by increasing angle.

* Columns 1 and 2 give the radial and angular bin centers in Å and radians.
  For zero-based indices :math:`b,c`, these are :math:`(b+1/2)\Delta r` and :math:`-\pi+(c+1/2)\Delta\theta`, with :math:`\Delta r=\mathtt{cutoff}/\mathtt{r\_num\_bins}` and :math:`\Delta\theta=2\pi/\mathtt{angular\_num\_bins}`.
* Column 3 gives the total ARDF.
* The remaining ``type_i_j`` columns give the partial ARDFs in the order of the requested pairs.

Examples
--------

Sample the total and three partial ARDFs every 1000 steps::

   compute_angular_rdf 8.0 400 100 1000 atom 0 0 atom 1 1 atom 0 1

Notes
-----

For the minimum-image displacement :math:`\mathbf d` from center to neighbor, :math:`r=|\mathbf d|` is the three-dimensional distance and :math:`\theta=\operatorname{atan2}(d_y,d_x)` is the azimuth.
Both bins exclude the lower edge and include the upper edge.
The last angular bin includes both :math:`-\pi` and :math:`\pi`.

For radial edges :math:`r_-,r_+` and angular width :math:`\Delta\theta` the bin volume and partial ARDF are

.. math::

   \Delta V=\frac{4\pi}{3}(r_+^3-r_-^3)\frac{\Delta\theta}{2\pi},
   \qquad g_{ab}(r,\theta)=\frac{V H_{ab}}{N_aN_b\,\Delta V}.

Here :math:`H_{ab}` counts ordered pairs of distinct atoms from type :math:`a` to type :math:`b` in the bin, :math:`N_a,N_b` are their populations and :math:`V` is the cell volume.
Reversing the pair shifts the azimuth by :math:`\pi` modulo :math:`2\pi`.
For the total ARDF, count all ordered pairs of distinct atoms and use the total atom count for both populations.
