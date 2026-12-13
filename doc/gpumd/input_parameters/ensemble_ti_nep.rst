.. _kw_ensemble_ti_nep:

``ensemble`` (TI_NEP)
=========================

This keyword is used to set up a nonequilibrium thermodynamic integration integrator between two :term:`NEP` models. See [Freitas2016]_ for more details on the nonequilibrium switching scheme.

Syntax
------

::

    ensemble ti_nep nep2 <filename> temp <temperature> [tperiod <tau_temperature>] [tequil <equilibrium_time> tswitch <switch_time>]

Parameters
----------

- ``nep2 <filename>`` specifies the second NEP model for this run.
- ``temp <temperature>`` sets the non-negative target temperature in K.
- ``tperiod <tau_temperature>`` sets the thermostat coupling period in time steps to a positive value (default ``100``).
- ``tequil <equilibrium_time>`` sets the number of equilibration steps at each endpoint.
- ``tswitch <switch_time>`` sets the number of switching steps in each direction.

The keyword-value pairs can appear in any order.
Specify both ``tequil`` and ``tswitch``, or omit both.
``tequil`` must be a non-negative integer and ``tswitch`` a positive integer.
When omitted, they are set to ``floor(0.1 * N)`` and ``floor(0.4 * N)``, respectively, where ``N`` is the number of run steps; the resulting ``tswitch`` must still be positive.
The run must contain at least ``2 * (tequil + tswitch)`` steps.

Use one :ref:`potential <kw_potential>` command for NEP1 (:math:`\lambda=0`).
The ``nep2`` parameter supplies NEP2 (:math:`\lambda=1`) for this run only.
Both models must cover the active species. GPUMD matches the elements in NEP2 to those in NEP1 by symbol.
A temperature-dependent NEP1 uses the specified target temperature. NEP2 must be independent of temperature.
Spin models and WPE are not supported.
This ensemble requires a single visible GPU and is incompatible with ``active``, :ref:`dump_observer <kw_dump_observer>`, and ``mc``.
The potential energy and pressure written by :ref:`dump_thermo <kw_dump_thermo>` are those of NEP1 throughout the run; use ``ti_nep.csv`` for the energies of both models.

Output
------

This command will produce a csv file ``ti_nep.csv``. The columns are lambda, dlambda, potential energy of NEP1 and potential energy of NEP2 (eV/atom). The file is only written during the switching.

This command will also produce a yaml file ``ti_nep.yaml``, which contains the Helmholtz free energy difference ``F_diff`` (:math:`F_{\rm NEP1} - F_{\rm NEP2}`, eV/atom) and the temperature.

Both files are overwritten by a subsequent ``ti_nep`` run in the same directory, so use separate directories for separate calculations.

Examples
--------

.. code-block:: text

    potential nep1.txt
    velocity 300
    ensemble ti_nep nep2 nep2.txt temp 300 tequil 10000 tswitch 40000
    run 100000

This command equilibrates for 10000 time steps with NEP1, switches lambda from 0 to 1 in 40000 time steps, equilibrates for 10000 time steps with NEP2, and switches lambda back from 1 to 0 in 40000 time steps.

Switching between defect states
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This ensemble has been used to compute the free energy difference between two charge states of a point defect [Hainer2025]_ and between polaronic states [Berger2026]_.
One NEP model is trained for one charge state and then relabeled for the other charge state; the original and the relabeled model are given as NEP1 and NEP2.
The resulting ``F_diff`` is the raw Helmholtz free energy difference between the two charge states, which goes into the expression for the formation free energy of the defect.

Notes
-----

Switching path
^^^^^^^^^^^^^^

The system is driven by the Hamiltonian

.. math::

   H(\lambda) = (1-\lambda) U_1 + \lambda U_2,

where :math:`U_1` and :math:`U_2` are the potential energies of the models specified by ``potential`` and ``nep2``, respectively.
Lambda is switched from 0 to 1 (forward) and back from 1 to 0 (backward), and the Helmholtz free energy difference :math:`F_{\rm NEP1} - F_{\rm NEP2}` is obtained from the average of the forward and backward work.
This is an NVT ensemble with a Langevin thermostat, so the free energy difference is evaluated at the volume of the simulation box.
