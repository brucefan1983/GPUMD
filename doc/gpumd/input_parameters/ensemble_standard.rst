.. _kw_ensemble_standard:

``ensemble`` (standard)
===========================

Select conventional classical MD at fixed energy (NVE), temperature (NVT), or temperature and pressure (NPT).

Syntax
------

::

    ensemble nve
    ensemble nvt_ber <T_1> <T_2> <T_coup>
    ensemble nvt_nhc <T_1> <T_2> <T_coup>
    ensemble nvt_bdp <T_1> <T_2> <T_coup>
    ensemble nvt_lan <T_1> <T_2> <T_coup>
    ensemble nvt_bao <T_1> <T_2> <T_coup>
    ensemble npt_ber <T_1> <T_2> <T_coup> <pressure_control_parameters>
    ensemble npt_scr <T_1> <T_2> <T_coup> <pressure_control_parameters>

.. _berendsen_thermostat:
.. _nose_hoover_chain_thermostat:
.. _bdp_thermostat:
.. _svr_thermostat:
.. _langevin_thermostat:

Parameters
----------

``nve`` uses velocity Verlet without a thermostat or barostat.
For NVT and NPT, ``T_1`` and ``T_2`` are the positive initial and final target temperatures in K.
The target changes linearly during the run.
For ``T_coup`` and ``p_coup``, see :ref:`units and suggested parameters <choice_of_parameters>`.

* ``nvt_ber`` uses Berendsen velocity scaling for equilibration [Berendsen1984]_.
* ``nvt_nhc`` uses a Nosé-Hoover chain [Tuckerman2010]_.
* ``nvt_bdp`` uses Bussi-Donadio-Parrinello stochastic velocity rescaling (SVR) [Bussi2007b]_.
* ``nvt_lan`` and ``nvt_bao`` use Langevin dynamics with the Bussi-Parrinello [Bussi2007a]_ and BAOAB [Leimkuhler2013]_ integrators, respectively.

.. _berendsen_barostat:
.. _stochastic_cell_rescaling:

``npt_ber`` uses Berendsen temperature and pressure control for equilibration.
For NPT sampling, ``npt_scr`` combines the BDP thermostat with stochastic cell rescaling [Bernetti2020]_.
For both methods, enter pressures and positive estimates of the elastic moduli in GPa.
A modulus above 2000 GPa disables pressure coupling for that component.

.. _standard_pressure_parameters:

Choose one of the following forms for ``pressure_control_parameters``:

* **Isotropic cell changes**

  .. code::

     <p_hydro> <C_hydro> <p_coup>

  The three box lengths change uniformly according to the hydrostatic pressure ``<p_hydro> = (p_xx + p_yy + p_zz)/3``.
  All directions must be periodic.
  The box must be orthogonal.

* **Independent box lengths**

  .. code::

     <p_xx> <p_yy> <p_zz> <C_xx> <C_yy> <C_zz> <p_coup>

  In this case, the simulation box must be orthogonal.
  The three box lengths will be controlled independently according to their respective target pressures.
  Any direction can be either periodic or nonperiodic and pressure control will only be effective in periodic directions.

* **Triclinic cell changes**

  .. code::

     <p_xx> <p_yy> <p_zz> <p_yz> <p_xz> <p_xy> <C_xx> <C_yy> <C_zz> <C_yz> <C_xz> <C_xy> <p_coup>

  The initial simulation box can be orthogonal or triclinic, and all directions must be periodic.
  All cell components will be controlled independently according to the 6 target pressure components.

  The corresponding elastic constants in Voigt notation are

  | ``C_xx=C_xxxx=C_11``, ``C_yy=C_yyyy=C_22``, ``C_zz=C_zzzz=C_33``,
  | ``C_yz=C_yzyz=C_44``, ``C_xz=C_xzxz=C_55``, ``C_xy=C_xyxy=C_66``

Output
------

None.

Examples
--------

Maintain a target temperature of 300 K using the BDP thermostat::

    ensemble nvt_bdp 300 300 100

Use isotropic Berendsen pressure control at 0 GPa, with an estimated modulus of 100 GPa::

    ensemble npt_ber 300 300 100 0 100 1000

Notes
-----

In ``nvt_ber`` and ``npt_ber``, a ``T_coup`` value of 100000 or more disables velocity rescaling.
With ``npt_ber`` this leaves only the barostat, which can be useful for two-phase melting calculations.
