.. _replica_remd_thermo:
.. index::
   single: gpumd output files; remd_thermo.out

``remd_thermo.out``
===================

Each row contains the step and three columns per replica::

  step target_temperature_0 potential_energy_0 volume_0 target_temperature_1 potential_energy_1 volume_1 ...

The three values are target temperature (K), total potential energy (eV) and volume (Å³).
Values are recorded after any exchange at that step.

A new file starts with the initial state.
Rows follow at exchanges, trajectory outputs, progress reports and the final step.
Use the step column for nonuniform sampling.
