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
#include "integrate/ensemble_lan.cuh"
#include "integrator.cuh"
#include "noise.cuh"
#include "sib.cuh"
#include "spin_ensemble.cuh"
#include "tspin.cuh"

Spin_Integrator::Spin_Integrator(MultiGPU* multigpu, Atom& atom, bool inertial)
  : multigpu_(multigpu)
{
  if (!inertial)
    atom.spin_velocity_initialized = false;
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& a = local.atom;
    const size_t size = 3 * static_cast<size_t>(a.number_of_atoms);
    if (
      !a.has_spin || a.spin_per_atom.size() != size || a.mforce_per_atom.size() != size ||
      a.spin_velocity_per_atom.size() != size ||
      a.type.size() != static_cast<size_t>(a.number_of_atoms))
      PRINT_INPUT_ERROR(
        "Spin integration requires complete spin, mforce, spin velocity and type arrays.");
    if (!inertial) {
      a.spin_velocity_initialized = false;
      a.spin_velocity_per_atom.fill_async(0.0, local.stream);
    }
  }
}

// Independent OU increments for the two half steps and the two kinds of velocity.
// Components 0..2 are reserved for the SIB/GLSD stochastic spin equations.
static __global__ void thermostat_velocity(
  int n,
  double c,
  double sigma,
  const double* mass,
  const double* factor,
  const int* type,
  const int* global_id,
  const int* labels,
  int fixed,
  int seed,
  int step,
  int component,
  double* velocity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (labels && labels[i] == fixed) || (factor && factor[type[i]] == 0.0))
    return;
  const int id = global_id ? global_id[i] : i;
  const double amplitude = sigma / sqrt(mass[i] * (factor ? factor[type[i]] : 1.0));
  for (int d = 0; d < 3; ++d) {
    const double noise =
      amplitude == 0.0 ? 0.0 : amplitude * gaussian(seed, id + 1, step, component + d);
    velocity[d * n + i] = c * velocity[d * n + i] + noise;
  }
}

void Spin_Ensemble::langevin_half(bool first, int step, const std::vector<Group>& group, Atom& atom)
{
  const double c = exp(-0.5 / temperature_coupling_);
  const double sigma = sqrt(-expm1(-1.0 / temperature_coupling_) * K_B * temperature);
  const int seed = use_spin_tspin_ ? spin_seed_ : spin_dynamics_seed_;
  const int component = first ? 3 : 9;
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    auto& a = local.atom;
    const int n = a.number_of_atoms;
    if (!n)
      continue;
    const auto& groups = multigpu_ ? multigpu_->local_group(p) : group;
    thermostat_velocity<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n,
      c,
      sigma,
      a.mass.data(),
      nullptr,
      nullptr,
      local.global_id,
      fixed_group >= 0 ? groups[fixed_grouping_method].label.data() : nullptr,
      fixed_group,
      seed,
      step,
      component,
      a.velocity_per_atom.data());
    GPU_CHECK_KERNEL
  }
  if (fixed_group < 0 || group[fixed_grouping_method].cpu_size[fixed_group] == 0) {
    if (multigpu_)
      momentum_.remove_momentum(*multigpu_);
    else
      Ensemble_LAN::remove_center_of_mass_velocity(atom.mass, atom.velocity_per_atom);
  }
  if (use_spin_tspin_) {
    const auto& tspin = static_cast<const Spin_TSPIN&>(*spin_integrator_);
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atom);
      auto& a = local.atom;
      const int n = a.number_of_atoms;
      if (!n)
        continue;
      thermostat_velocity<<<(n + 127) / 128, 128, 0, local.stream>>>(
        n,
        c,
        sigma,
        a.mass.data(),
        tspin.mass_factors(p),
        a.type.data(),
        local.global_id,
        nullptr,
        -1,
        seed,
        step,
        component + 3,
        a.spin_velocity_per_atom.data());
      GPU_CHECK_KERNEL
    }
  }
}

bool Spin_Ensemble::uses_lattice_midpoint() const
{
  return spin_lattice_enabled_ && (use_spin_glsd_ || (use_spin_sib_ && !lattice_));
}

Spin_Ensemble::~Spin_Ensemble() = default;
void Spin_Ensemble::initialize_run(
  double time_step, Atom& atom, Box& box, const std::vector<Group>& group)
{
  if (!lattice_ && spin_lattice_enabled_ && (!std::isfinite(time_step) || time_step <= 0.0))
    PRINT_INPUT_ERROR("Coupled spin dynamics requires a finite positive timestep.");
  if (force_.get_number_of_potentials() != 1)
    PRINT_INPUT_ERROR("A spin ensemble requires one NEP-spin potential.");
  potential_ = dynamic_cast<Spin_Potential*>(&force_.get_potential(0));
  if (!potential_)
    PRINT_INPUT_ERROR("A spin ensemble requires a NEP-spin potential.");
  const auto& spin_types = potential_->spin_types();

  if (lattice_) {
    if (multigpu_)
      lattice_->bind(*multigpu_);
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
  spin_integrator_.reset();
  if (use_spin_tspin_) {
    spin_integrator_.reset(new Spin_TSPIN(
      type == EnsembleType::MTTK || type == EnsembleType::NVT_NHC,
      temperature1_,
      temperature_coupling_,
      time_step,
      spin_mass_factor_by_type_,
      spin_seed_,
      spin_types,
      atom,
      multigpu_));
    spin_integrator_->temperature = temperature;
  } else if (use_spin_sib_) {
    spin_integrator_.reset(new Spin_SIB(
      spin_sib_alpha_,
      spin_dynamics_gamma_,
      spin_dynamics_temperature_,
      spin_dynamics_seed_,
      atom,
      multigpu_));
    spin_integrator_->temperature = temperature;
  } else if (use_spin_glsd_) {
    spin_integrator_.reset(new Spin_GLSD(
      spin_dynamics_gamma_,
      spin_glsd_mobility_,
      spin_dynamics_temperature_,
      spin_glsd_midpoint_tol_,
      spin_dynamics_seed_,
      spin_types,
      atom,
      multigpu_));
    spin_integrator_->temperature = temperature;
  }

  if (type == EnsembleType::MTTK)
    pressure_virial_.resize(partition_count());
  if (!use_spin_tspin_)
    modifiers_.fields().resize(partition_count());
  if (uses_lattice_midpoint()) {
    atom.enable_unwrapped_position();
    if (multigpu_)
      multigpu_->prepare_images();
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
  if (use_spin_glsd_)
    static_cast<Spin_GLSD&>(*spin_integrator_).report_iterations();
  if (lattice_)
    lattice_->finalize_run(atom, box);
}
void Spin_Ensemble::set_step_temperature(int step, int steps)
{
  temperature = temperature1_ + (temperature2_ - temperature1_) * (double(step) / steps);
  if (lattice_)
    lattice_->temperature = temperature;
  spin_integrator_->temperature = temperature;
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
    if (multigpu_)
      multigpu_->update_unwrapped_position(box);
    else
      atom.update_unwrapped_position(box);
    start_position_.initialize(multigpu_, atom.number_of_atoms, 3);
    for (int p = 0; p < partition_count(); ++p) {
      Local local(multigpu_, p, atom);
      start_position_.fields()[p].copy_from_device_async(
        local.atom.unwrapped_position.data(), local.stream);
    }
    start_box_ = box;
  }
  if (lattice_)
    lattice_->compute1(dt, step, steps, group, box, atom, thermo);
  else if (spin_lattice_enabled_) {
    if (type == EnsembleType::NVT_LAN)
      langevin_half(true, step, group, atom);
    velocity_verlet(true, dt, group, atom);
  }
  spin_integrator_->compute1(dt, atom);
  // Capture the next potential evaluation before Actions add their increments.
  // The request is consumed there, so the corrector cannot overwrite it.
  if (!use_spin_tspin_)
    potential_->request_force_snapshot(modifiers_.fields());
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
  if (use_spin_tspin_)
    spin_integrator_->compute2(dt, atom);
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
    if (spin_lattice_enabled_) {
      velocity_verlet(false, dt, group, atom);
      if (type == EnsembleType::NVT_LAN)
        langevin_half(false, step, group, atom);
    }
    find_thermo(box.get_volume(), group, atom, thermo);
  }
  if (!use_spin_tspin_ && !midpoint) {
    if (multigpu_)
      multigpu_->update_unwrapped_position(box);
    else
      atom.update_unwrapped_position(box);
    refresh_endpoint(dt, force, box, atom, group, thermo);
  }
}
