.. _kw_ensemble_sib:
.. _kw_nve_sib:
.. _kw_nvt_sib:
.. _kw_npt_sib:
.. _kw_nvt_lan_sib:
.. index::
   single: nvt_lan_sib (keyword in run.in)
   single: nve_sib (keyword in run.in)
   single: nvt_sib (keyword in run.in)
   single: npt_sib (keyword in run.in)
   single: SIB spin integrator

``ensemble`` (SIB)
======================

The semi-implicit B (SIB) integrator propagates the direction of each
``spin:R:3`` vector with the stochastic Landau--Lifshitz--Gilbert equation.
It preserves each vector's initial magnitude and uses
``mforce:R:3`` from a Spin potential as
:math:`\boldsymbol H=-\partial E/\partial\boldsymbol S`.

Syntax
------

For spin-only dynamics with a fixed lattice, use::

    ensemble nve_sib [alpha <value>] [gamma <value>] [stemp <-1|value>] [seed <value>]

For fixed-cell dynamics, use::

    ensemble nvt_sib <T_1> <T_2> <T_coup> [lattice on|off] [alpha <value>] [gamma <value>] [stemp <-1|0|value>] [seed <value>]

For pressure-controlled dynamics, use::

    ensemble npt_sib temp <T_1> <T_2> <pressure_terms> [tperiod <tau_temp>] [pperiod <tau_press>] [alpha <value>] [gamma <value>] [stemp <-1|0|value>] [seed <value>]

The MTTK portion of ``npt_sib`` has the same syntax as
:ref:`npt_mttk <kw_ensemble_mttk>`. SIB options must follow all MTTK options.

For coupled fixed-cell dynamics, use::

    ensemble nve_sib lattice on [alpha 0] [gamma <value>] [stemp <-1|value>]
    ensemble nvt_lan_sib <T_1> <T_2> <T_coup> [alpha <value>] [gamma <value>] [stemp <-1|0|value>] [seed <value>]

With ``nve_sib lattice on``, velocity Verlet advances the atoms without a
thermostat. Keep ``alpha`` at zero (the default). At zero damping, a positive
``stemp`` has no effect on the trajectory.
The conservative spin motion is precession and preserves each initial length.
Monitor the sum of lattice kinetic and potential energies. The lattice kick
uses forces evaluated at the corrected endpoint spins.

With ``nvt_lan_sib``, the lattice uses Langevin half steps with the same
coupling and center-of-mass treatment as
:ref:`nvt_lan_tspin <kw_nvt_lan_tspin>`. Both temperature targets may be
zero. The spin step retains its native Gilbert damping and rotational noise.
``stemp 0`` follows the lattice target, ``stemp -1`` suppresses spin noise,
and positive ``stemp`` selects a separate spin temperature. Setting
``alpha 0`` turns off the spin bath while the lattice stays thermostatted.
The lattice and spin noise use separate draws from ``seed``. See :ref:`spin_restart`.

Parameters
----------

``T_1``, ``T_2``
  Initial and final temperatures in K. SIB uses the linearly ramped target
  temperature for its thermal magnetic noise. With lattice dynamics enabled,
  the same target also controls the lattice thermostat.

``T_coup``
  Lattice thermostat coupling period in time steps. It remains
  required by ``nvt_sib`` when ``lattice off`` but then does not alter the
  spin equation.

``lattice on|off``
  For ``nvt_sib``, defaults to ``on``. ``off`` keeps atomic
  positions and velocities fixed.

``alpha <value>``
  Dimensionless Gilbert damping coefficient. It must be finite and
  non-negative. The default is ``0``; thermal noise is then also zero.

``gamma <value>``
  Positive gyromagnetic factor :math:`\gamma/\hbar` in
  :math:`(\mathrm{eV\,ps})^{-1}`. The default is
  :math:`2/\hbar=3038.53\ (\mathrm{eV\,ps})^{-1}` in GPUMD's unit system.

``stemp <-1|0|value>``
  Controls the thermal magnetic noise. ``-1`` disables it while retaining
  deterministic damping, ``0`` follows the ensemble target temperature, and
  a positive value fixes the spin-noise temperature in K. The default is
  ``0``.

  For ``nve_sib``, the default is ``-1`` because there is no lattice target
  temperature. A fixed positive spin temperature is accepted, while ``0`` is
  rejected. Omit ``lattice on`` to retain fixed-lattice dynamics with these spin-bath options.

``seed <value>``
  Positive integer for counter-based Gaussian noise. The default is
  ``12345``. A given atom, timestep, and seed always receive the same noise.

Output
------

None.

Examples
--------

Propagate spins deterministically while keeping the lattice fixed::

    ensemble nve_sib alpha 0.1 stemp -1 seed 12345

Propagate only spins at 300 K::

    ensemble nvt_sib 300 300 100 lattice off alpha 0.1 seed 12345

Run coupled spin--lattice dynamics with the physical default gyromagnetic
ratio::

    ensemble nvt_sib 300 300 100 lattice on alpha 0.1

Run isotropic pressure-controlled spin--lattice dynamics::

    ensemble npt_sib temp 300 300 iso 0 0 tperiod 100 pperiod 1000 alpha 0.1 seed 12345

Notes
-----

SIB requires one Spin potential, ``spin:R:3`` on every atom, a positive
timestep, ``alpha >= 0``, ``gamma > 0``, and a
positive seed. Target temperatures are only required by the NVT/NPT forms. A
zero spin vector remains zero. ``npt_sib`` always includes
lattice and cell dynamics and therefore does not accept ``lattice off``.
SIB propagates nonzero moments of elements listed in ``spin_type``. Moments
of other elements are masked to zero, receive no magnetic noise, and remain
zero. The initial magnitude of each active moment is conserved.

For variable-magnitude dynamics, use :ref:`GLSD <kw_ensemble_glsd>`.

Method
^^^^^^

For a unit direction :math:`\boldsymbol e_n`, SIB forms

.. math::

   \boldsymbol\Omega =
   \frac{\gamma\Delta t}{1+\alpha^2}
   [\boldsymbol H+\alpha(\boldsymbol e\times\boldsymbol H)]
   +\boldsymbol\Omega_\mathrm{th}.

SIB uses a predictor and a corrected rotation, with the magnetic field evaluated at the midpoint.
The same thermal increment is used in both stages.

The angular-noise standard deviation for a spin magnitude :math:`\mu_s`
follows from matching its variance to the damping mobility
:math:`\gamma\alpha/(1+\alpha^2)` (fluctuation--dissipation):

.. math::

   \sigma_\Omega =
   \sqrt{\frac{2\alpha\gamma k_B T\Delta t}{\mu_s(1+\alpha^2)}}.
