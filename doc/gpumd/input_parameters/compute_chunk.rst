.. _kw_compute_chunk:
.. index::
   single: compute_chunk (keyword in run.in)

``compute_chunk``
=====================

Average quantities in spatial bins.
Atoms are reassigned at each sample as they move between bins.
For fixed atom groups, use :ref:`compute <kw_compute>`.

Syntax
------

::

  compute_chunk <sample_interval> <output_interval> <style> <dim> lower <delta> ... {<quantity>}

Parameters
----------

* ``sample_interval`` gives the number of MD steps between samples.
  ``output_interval`` gives the number of samples in a block.
  Both are positive integers.
* For ``style`` choose ``bin/1d``, ``bin/2d`` or ``bin/3d``.
  Supply one ``<dim> lower <delta>`` triplet for each dimension.
* Choose distinct axes ``x``, ``y`` or ``z``.
  Each axis selects a fractional coordinate along a cell vector.
  Bins start at the lower face and run parallel to that face, including in triclinic cells.
* ``delta`` sets the positive bin width in Å when the command is read.
  For face spacing :math:`L=V/A`, the number of bins is :math:`\lceil L/\delta\rceil`.
  The last bin uses its actual width, which may be smaller than :math:`\delta`.

Choose one or more distinct quantities in any order.

* ``temperature`` in K
* ``density/number`` in atoms/Å³ or ``density/mass`` in amu/Å³
* Cartesian velocities ``vx``, ``vy``, ``vz`` in Å/fs
* Cartesian forces ``fx``, ``fy``, ``fz`` in eV/Å

Periodic coordinates wrap into the cell.
At a free boundary, atoms outside the cell enter the nearest end bin.
Bin boundaries stay fixed in fractional coordinates as the cell changes.

Output
------

.. _compute_chunk_out:

Each complete block of samples appends one line per bin to ``compute_chunk.out``, with no separator between blocks::

  <chunk_id> <coord1> [<coord2>] [<coord3>] <avg_count> <value1> [<value2>] ...

* Bin IDs start at 0, with the first specified axis varying fastest.
* The bin centers (Å from each lower face), atom count and densities are arithmetic means over samples.
  Each density uses the bin volume at that sample.
* Requested values follow in command order.
  Velocities and forces are sums over all atoms in the bin across all samples divided by the accumulated atom count :math:`N_{\rm sum}`.
  Temperature is :math:`2\sum E_{\rm k}/(k_{\rm B} f_{\rm sum})`, including any streaming motion.
  The accumulated number of free velocity components :math:`f_{\rm sum}` excludes components prescribed by ``fix`` or ``move`` at each sample.
  A bin with no free components reports zero temperature.
  A bin empty throughout a block gives zero for these quantities.

Examples
--------

Sample every 10 steps and write temperature and density profiles every 1000 steps::

  compute_chunk 10 100 bin/1d z lower 1.0 temperature density/number

Measure a velocity field on an :math:`xz` grid::

  compute_chunk 10 100 bin/2d x lower 2.0 z lower 2.0 vx vz

Notes
-----

Multiple ``compute_chunk`` commands in one run share the same file.
Configure spatial heat baths separately with :ref:`ensemble heat_lan <kw_ensemble_heat>`.
