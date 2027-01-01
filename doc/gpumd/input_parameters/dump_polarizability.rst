.. _kw_dump_polarizability:
.. index::
   single: dump_polarizability (keyword in run.in)

``dump_polarizability``
===========================

Predict the polarizability during MD using a response model independent of the potential driving the simulation.

Syntax
------

.. code::

   dump_polarizability <interval> <nep_file>

Parameters
----------

``interval`` is the positive number of MD steps between predictions.

``nep_file`` is a :ref:`NEP model file <nep_txt>` with ``model nep_polarizability``.

.. _gpumd_polarizability_out:

Output
------

.. index::
   single: polarizability.out (output file)

Each run appends a ``#`` header and one row per sample to ``polarizability.out``::

   step pol_xx pol_yy pol_zz pol_xy pol_yz pol_zx

The step index starts at zero within each run, so an interval of 100 gives 99 as the first value.
The polarizability components are sums over all atoms in the units used to train the response model.

Examples
--------

Predict the polarizability every 100 steps::

   dump_polarizability 100 nep_polarizability.txt

Notes
-----

None.
