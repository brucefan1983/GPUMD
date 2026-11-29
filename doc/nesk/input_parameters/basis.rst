.. _kw_nesk_basis:
.. index::
   single: basis (keyword in nesk.in)

``basis``
=========

This keyword selects the atomic orbital basis used to construct the tight-binding Hamiltonian.

Syntax
------

::

  basis <name>

Parameters
----------

The available bases are:

.. list-table::
   :header-rows: 1
   :widths: 25 55 20

   * - Name
     - Orbitals on each atom
     - Count
   * - ``sp3``
     - One :math:`s` and three :math:`p` orbitals
     - 4
   * - ``sp3sstar``
     - One :math:`s`, three :math:`p`, and one :math:`s^*` orbital
     - 5
   * - ``sp3d5``
     - One :math:`s`, three :math:`p`, and five :math:`d` orbitals
     - 9
   * - ``sp3d5sstar``
     - One :math:`s`, three :math:`p`, five :math:`d`, and one :math:`s^*` orbital
     - 10

The selected basis applies to every atom.
Each orbital shell has one environment-dependent onsite energy.
See :ref:`the model description <nesk_model>` for the construction of onsite and hopping terms.

Default
-------

``basis sp3``

Examples
--------

::

  basis sp3d5
