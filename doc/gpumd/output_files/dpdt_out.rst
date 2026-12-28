.. _dpdt_out:
.. index::
   single: dpdt.out (output file)

``dpdt.out``
============

:ref:`compute_dpdt <kw_compute_dpdt>` appends a ``#`` header and one row per sample.
Time and accumulated dipole change start at zero for each run.

File format
-----------

* Column 1 gives time in fs, starting at the first sampling time :math:`\delta t`.
* Columns 2–4 (``dpdt_x dpdt_y dpdt_z``) give the total dipole derivative in e Å/fs.
* Columns 5–7 (``P_x P_y P_z``) give the change in total dipole moment in e Å.

For atomic Born effective charges :math:`Z^*_i` in units of e and velocities :math:`\boldsymbol v_i` in Å/fs, the integral uses the derivative at the end of each interval.

.. math::

   \dot M_\alpha(t) = \sum_{i,\beta} Z^*_{i,\alpha\beta}(t) v_{i,\beta}(t),
   \qquad
   \Delta M_\alpha(n\delta t)=\delta t\sum_{j=1}^n\dot M_\alpha(j\delta t).

For a fixed cell, divide the dipole change by the volume to obtain the polarization change.
