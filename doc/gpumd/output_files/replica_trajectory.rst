.. _replica_trajectory:
.. index::
   single: gpumd output files; replica trajectories

Replica trajectory files
========================

:ref:`Replica dump_xyz <replica_kw_dump_xyz>` writes extended XYZ frames with positions in Å and times in fs.

REMD
----

For ``trajectory.xyz``, the filenames are ``trajectory_replica_0.xyz``, ``trajectory_replica_1.xyz``, etc.
Each file follows one replica from its first scheduled output, after any exchange at that step and before a pending box update.

* The frame header gives ``Time``, production ``step``, ``replica``, ``temperature_label``, ``target_temperature`` (K), ``pbc``, ``Lattice`` (Å) and ``Properties``.
* NPT adds ``condition_label``, ``target_pressure`` (GPa) and total ``potential_energy`` (eV).
  Here ``temperature_label`` also holds the combined condition label.
  Its temperature index is ``condition_label % M_T``.
* Optional properties are ``mass`` (amu), ``vel`` (Å/fs), ``forces`` (eV/Å), ``energy_atom`` (eV) and ``virial`` (eV), in this order.
  The nine virial components follow ``xx xy xz yx yy yz zx zy zz``.

To follow a fixed temperature in NVT, select the frame carrying the desired temperature label at each output step across all files.
For NPT, use the :ref:`condition table <replica_remd_npt_output>` to match both temperature and pressure.

PRD
---

One file with the specified name contains the initial quenched basin and subsequent accepted transitions.
The header gives ``dynamics_step``, ``clock_step``, ``Time``, ``event``, ``correlated``, ``replica`` and ``initial``.
The initial frame has ``initial=1`` and ``replica=-1``.
