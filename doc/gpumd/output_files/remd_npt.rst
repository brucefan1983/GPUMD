.. _replica_remd_npt_output:

NPT REMD output files
=====================

For :ref:`NPT REMD <replica_remd_npt>`, use zero-based condition labels ``p_index * M_T + t_index``.
Temperatures are in K, pressures in GPa, total potential energies in eV and volumes in Å³.

``remd_npt_conditions.out``
---------------------------

Written once and overwritten on resume. Full column order::

  label temperature_index pressure_index temperature pressure

Use this table to collect equilibrium samples by condition across replicas.

``remd_npt_exchange.out``
-------------------------

One row per attempted pair, describing states before swapping::

  step direction replica_i replica_j label_a label_b T_a T_b P_a P_b E_i E_j V_i V_j log_acceptance_ratio acceptance_probability accepted

``direction`` is ``T`` or ``P``.
``accepted`` is 1 on acceptance and 0 otherwise.

``remd_npt_status.out``
-----------------------

A new file starts with the initial assignments.
Subsequent rows follow exchanges, trajectory outputs and the final step::

  step condition_label_of_replica_0 condition_label_of_replica_1 ...

``remd_npt_thermo.out``
-----------------------

Column order is one production step followed by three columns per replica::

  step condition_label_0 potential_energy_0 volume_0 condition_label_1 potential_energy_1 volume_1 ...

Values describe the state after any exchange and before a pending SCR box update.
New files include the initial state.
Rows also appear at exchange, trajectory, progress-report and final steps.
Use the step column for nonuniform sampling.

``remd_npt_pairs.out``
----------------------

At normal completion GPUMD overwrites this file with one row per neighboring condition pair::

  direction label_a label_b T_a T_b P_a P_b attempts accepted acceptance_ratio average_probability

``acceptance_ratio`` gives the fraction of attempts accepted and ``average_probability`` the mean Metropolis probability.
Both are zero for unattempted pairs.

On resume the exchange, status and thermo files append.
See also the :ref:`trajectory <replica_trajectory>` and :ref:`restart <replica_restart>` files.
