.. _kappa_out:
.. index::
   single: kappa.out (output file)

``kappa.out``
=============

:ref:`compute_hnemd <kw_compute_hnemd>` appends one thermal-conductivity estimate per complete block of ``output_interval`` MD steps.
Cumulatively average the rows for a running estimate.

File format
-----------

For a positive field along :math:`\mu`, the five columns in W/(m K) are

.. math::

   \kappa_{x\mu}^{\rm in},\quad\kappa_{x\mu}^{\rm out},\quad
   \kappa_{y\mu}^{\rm in},\quad\kappa_{y\mu}^{\rm out},\quad\kappa_{z\mu}.

Add the in-plane and out-of-plane contributions [Fan2019]_ in columns 1 and 2 for :math:`\kappa_{x\mu}` and 3 and 4 for :math:`\kappa_{y\mu}`.
These estimates use the potential heat current.
When convection matters, see :ref:`compute_hnemdec <kw_compute_hnemdec>` and :ref:`onsager.out <onsager_out>`.
