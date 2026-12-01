/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*
Spin ensemble implementation.

Major contributors:
  Chengbing Chen: Initial implementation.
*/

#include "glsd.cuh"
#include "integrator.cuh"
#include "noise.cuh"
#include "sib.cuh"
#include "spin_ensemble.cuh"
#include "tspin.cuh"
#include <limits>

// Independent OU increments for the two half steps and the two kinds of velocity.
// Components 0..2 are reserved for the SIB/GLSD stochastic spin equations.
static __global__ void thermostat_velocity(
  int n,
  double c,
  double sigma,
  const double* mass,
  const double* factor,
  const int* labels,
  int fixed,
  int seed,
  std::uint64_t step,
  int component,
  double* velocity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (labels && labels[i] == fixed) || (factor && factor[i] == 0.0))
    return;
  const double amplitude = sigma / sqrt(mass[i] * (factor ? factor[i] : 1.0));
  for (int d = 0; d < 3; ++d) {
    const double noise =
      amplitude == 0.0 ? 0.0 : amplitude * gaussian(seed, i + 1, step, component + d);
    velocity[d * n + i] = c * velocity[d * n + i] + noise;
  }
}

void Spin_Ensemble::langevin_half(bool first, const std::vector<Group>& group, Atom& atom)
{
  const int n = atom.number_of_atoms;
  const double c = exp(-0.5 / temperature_coupling);
  const double sigma = sqrt(-expm1(-1.0 / temperature_coupling) * K_B * temperature);
  const int seed = use_spin_tspin ? spin_seed : spin_dynamics_seed;
  const int component = first ? 3 : 9;
  thermostat_velocity<<<(n + 127) / 128, 128>>>(
    n,
    c,
    sigma,
    atom.mass.data(),
    nullptr,
    fixed_group >= 0 ? group[fixed_grouping_method].label.data() : nullptr,
    fixed_group,
    seed,
    atom.spin_langevin_step,
    component,
    atom.velocity_per_atom.data());
  GPU_CHECK_KERNEL
  if (use_spin_tspin) {
    const auto& tspin = static_cast<const Spin_TSPIN&>(*spin_integrator);
    thermostat_velocity<<<(n + 127) / 128, 128>>>(
      n,
      c,
      sigma,
      atom.mass.data(),
      tspin.mass_factors(),
      nullptr,
      -1,
      seed,
      atom.spin_langevin_step,
      component + 3,
      atom.spin_velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

void Spin_Ensemble::verlet_lattice(
  bool first, double dt, const std::vector<Group>& group, Atom& atom)
{
  velocity_verlet(
    first,
    dt,
    group,
    atom.mass,
    atom.force_per_atom,
    atom.position_per_atom,
    atom.velocity_per_atom);
}

bool Spin_Ensemble::uses_lattice_midpoint() const
{
  return spin_lattice_enabled && (use_spin_glsd || (use_spin_sib && !lattice_));
}

Spin_Ensemble::~Spin_Ensemble() = default;
void Spin_Ensemble::initialize_run(
  double time_step, Atom& atom, Box& box, const std::vector<Group>& group)
{
  if (!lattice_ && spin_lattice_enabled && (!std::isfinite(time_step) || time_step <= 0.0))
    PRINT_INPUT_ERROR("Coupled spin dynamics requires a finite positive timestep.");
  if (force_.get_number_of_potentials() != 1)
    PRINT_INPUT_ERROR("A spin ensemble requires one NEP-spin potential.");
  potential_ = dynamic_cast<Spin_Potential*>(&force_.get_potential(0));
  if (!potential_)
    PRINT_INPUT_ERROR("A spin ensemble requires a NEP-spin potential.");
  const auto& spin_types = potential_->spin_types();

  if (lattice_) {
    lattice_->fixed_group = fixed_group;
    lattice_->move_group = move_group;
    lattice_->fixed_grouping_method = fixed_grouping_method;
    lattice_->move_grouping_method = move_grouping_method;
    if (move_group >= 0)
      for (int i = 0; i < 3; ++i)
        lattice_->move_velocity[i] = move_velocity[i];
    lattice_->deform_x = deform_x;
    lattice_->deform_y = deform_y;
    lattice_->deform_z = deform_z;
    lattice_->deform_xy = deform_xy;
    lattice_->deform_xz = deform_xz;
    lattice_->deform_yz = deform_yz;
    lattice_->temperature = temperature;
  }
  if (lattice_)
    lattice_->initialize_run(time_step, atom, box, group);
  spin_integrator.reset();
  if (use_spin_tspin) {
    spin_integrator.reset(new Spin_TSPIN(
      type == EnsembleType::MTTK || type == EnsembleType::NVT_NHC,
      temperature1,
      temperature_coupling,
      time_step,
      spin_mass_factor_by_type,
      spin_seed,
      spin_types,
      atom));
    spin_integrator->temperature = temperature;
  } else if (use_spin_sib) {
    spin_integrator.reset(new Spin_SIB(
      spin_sib_alpha, spin_dynamics_gamma, spin_dynamics_temperature, spin_dynamics_seed, atom));
    spin_integrator->temperature = temperature;
  } else if (use_spin_glsd) {
    spin_integrator.reset(new Spin_GLSD(
      spin_dynamics_gamma,
      spin_glsd_mobility,
      spin_dynamics_temperature,
      spin_glsd_midpoint_tol,
      spin_dynamics_seed,
      spin_types,
      atom));
    spin_integrator->temperature = temperature;
  }

  if (type == EnsembleType::MTTK)
    pressure_virial_.resize(6 * static_cast<size_t>(atom.number_of_atoms));
  if (!use_spin_tspin) {
    const size_t n = atom.number_of_atoms;
    modifiers_.force.resize(3 * n);
    modifiers_.mforce.resize(3 * n);
    modifiers_.energy.resize(n);
    modifiers_.virial.resize(9 * n);
  }
  if (uses_lattice_midpoint()) {
    atom.enable_unwrapped_position();
    start_position_.resize(3 * atom.number_of_atoms);
    endpoint_position_.resize(3 * atom.number_of_atoms);
    endpoint_images_.resize(3 * atom.number_of_atoms);
  }
}

void Spin_Ensemble::initialize_before_first_step(
  double dt,
  int steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (lattice_) {
    // The first lattice step uses the virial from the initial force evaluation.
    prepare_pressure_virial(atom);
    lattice_->initialize_before_first_step(dt, steps, group, box, atom, thermo);
  }
}
void Spin_Ensemble::finalize_run(const Atom& atom, const Box& box)
{
  if (use_spin_glsd)
    static_cast<Spin_GLSD&>(*spin_integrator).report_iterations();
  if (lattice_)
    lattice_->finalize_run(atom, box);
}
void Spin_Ensemble::set_step_temperature(int step, int steps)
{
  temperature = temperature1 + (temperature2 - temperature1) * (double(step) / steps);
  if (lattice_)
    lattice_->temperature = temperature;
  spin_integrator->temperature = temperature;
}
void Spin_Ensemble::compute1(
  double dt,
  int step,
  int steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  set_step_temperature(step, steps);
  if (uses_lattice_midpoint()) {
    atom.update_unwrapped_position(box);
    start_position_.copy_from_device(atom.unwrapped_position.data());
    start_box_ = box;
  }
  if (lattice_)
    lattice_->compute1(dt, step, steps, group, box, atom, thermo);
  else if (spin_lattice_enabled) {
    if (type == EnsembleType::NVT_LAN) {
      if (atom.spin_langevin_step == std::numeric_limits<std::uint64_t>::max())
        PRINT_INPUT_ERROR("Spin Langevin noise counter exhausted.");
      langevin_half(true, group, atom);
    }
    verlet_lattice(true, dt, group, atom);
  }
  spin_integrator->compute1(
    dt, atom, type == EnsembleType::NVT_LAN ? atom.spin_langevin_step : step);
  // Capture the next potential evaluation before Actions add their increments.
  // The request is consumed there, so the corrector cannot overwrite it.
  if (!use_spin_tspin)
    potential_->request_force_snapshot(modifiers_);
}
void Spin_Ensemble::compute2(
  double dt,
  int step,
  int steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
  set_step_temperature(step, steps);
  const bool midpoint = uses_lattice_midpoint();
  // Finish the spin step and evaluate endpoint forces before the final lattice kick.
  if (use_spin_tspin)
    spin_integrator->compute2(dt, atom);
  if (midpoint)
    refresh_endpoint(dt, force, box, atom, group, thermo);
  if (lattice_) {
    // GLSD already projected the corrected virial in refresh_endpoint.
    if (!midpoint)
      prepare_pressure_virial(atom);
    lattice_->compute2(dt, step, steps, group, box, atom, thermo, force);
    energy_transferred[0] = lattice_->energy_transferred[0];
    energy_transferred[1] = lattice_->energy_transferred[1];
    energy_transferred_n = lattice_->energy_transferred_n;
  } else {
    if (spin_lattice_enabled) {
      verlet_lattice(false, dt, group, atom);
      if (type == EnsembleType::NVT_LAN) {
        langevin_half(false, group, atom);
        ++atom.spin_langevin_step;
      }
    }
    find_thermo(
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      atom.virial_per_atom,
      thermo);
  }
  if (!use_spin_tspin && !midpoint) {
    box.set_is_orthogonal();
    atom.update_unwrapped_position(box);
    refresh_endpoint(dt, force, box, atom, group, thermo);
  }
}
