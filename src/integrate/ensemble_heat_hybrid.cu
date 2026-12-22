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

/*---------------------------------------------------------------------------------------------------------------------------

    Hybrid local heat baths with Nose-Hoover chain and Langevin thermostats.

    heat_hybrid can be used to perform NEMD simulations using both Nose-Hoover
    and Langevin thermostats. It can be used to analyze systems with a single heat source
    and multiple heat sinks. This functionality requires a minimum of two thermal reservoirs.

    Syntax :
    Example 1: system with a single heat source and sink
    ensemble    heat_hybrid nhc lan <T> <T_coup> <T_coup> <delta_T> <label_source> <label_sink>

    Example 2: system with a single heat source and multiple heat sinks
    ensemble    heat_hybrid lan nhc nhc <T> <T_coup> <T_coup> <T_coup> <delta_T> <label_source>
<label_sink1> <label_sink2>

Major contributors:
  Vivekkumar Panneerselvam: Initial implementation.
  Zheyong Fan: Reduced thermostat memory allocations.
------------------------------------------------------------------------------------------------------------------------------*/

#include "ensemble_heat_hybrid.cuh"
#include "ensemble_nhc.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#define DIM 3

static __global__ void gpu_scale_velocity_n_groups(
  const int number_of_particles,
  const int num_groups,
  const int* g_group_labels, // Array of group labels to scale
  const double* g_factors,   // Array of scaling factors (one per group)
  const int* g_atom_label,
  const double* g_vcx,
  const double* g_vcy,
  const double* g_vcz,
  double* g_vx,
  double* g_vy,
  double* g_vz)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_particles) {
    int atom_label = g_atom_label[n];
    double factor = 1.0;

    // Find if this atom belongs to any of the groups we're scaling
    for (int i = 0; i < num_groups; i++) {
      if (atom_label == g_group_labels[i]) {
        factor = g_factors[i];
        break;
      }
    }

    if (factor != 1.0) {
      double vcx = g_vcx[atom_label];
      double vcy = g_vcy[atom_label];
      double vcz = g_vcz[atom_label];

      // Scale velocity while conserving momentum
      g_vx[n] = vcx + factor * (g_vx[n] - vcx);
      g_vy[n] = vcy + factor * (g_vy[n] - vcy);
      g_vz[n] = vcz + factor * (g_vz[n] - vcz);
    }
  }
}

void Ensemble_Heat_Hybrid::scale_velocity_groups(const Group& group, Atom& atom)
{
  if (multigpu_) {
    for (size_t i = 0; i < nhc_labels_.size(); ++i)
      scale_group(nhc_labels_[i], nhc_factors_[i]);
    return;
  }
  gpu_nhc_factors_.copy_from_host(nhc_factors_.data());
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_scale_velocity_n_groups<<<(n + 127) / 128, 128>>>(
    n,
    nhc_labels_.size(),
    gpu_nhc_labels_.data(),
    gpu_nhc_factors_.data(),
    group.label.data(),
    group_com_velocity_x_.data(),
    group_com_velocity_y_.data(),
    group_com_velocity_z_.data(),
    v,
    v + n,
    v + 2 * n);
  GPU_CHECK_KERNEL
}

Ensemble_Heat_Hybrid::Ensemble_Heat_Hybrid(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  type = EnsembleType::HEAT_HYBRID;
  if (num_param < 9) {
    PRINT_INPUT_ERROR("ensemble heat_hybrid needs at least 7 parameters.");
  }

  num_thermostats_ = 0;
  while (num_thermostats_ + 2 < num_param) {
    const std::string& type_str = tokens[2 + num_thermostats_];
    if (type_str == "nhc") {
      thermostat_type_.push_back(0);
      ++num_thermostats_;
    } else if (type_str == "lan") {
      thermostat_type_.push_back(1);
      ++num_thermostats_;
    } else {
      break;
    }
  }
  if (num_thermostats_ < 2) {
    PRINT_INPUT_ERROR("Heat-hybrid needs at least 2 thermostats.");
  }

  int idx = 2 + num_thermostats_;
  if (idx >= num_param || !is_valid_real(tokens[idx], &temperature)) {
    PRINT_INPUT_ERROR("Temperature should be a number.");
  }
  if (temperature <= 0.0) {
    PRINT_INPUT_ERROR("Temperature should > 0.");
  }
  ++idx;

  coupling_.resize(num_thermostats_);
  for (int n = 0; n < num_thermostats_; ++n) {
    if (idx >= num_param || !is_valid_real(tokens[idx], &coupling_[n])) {
      PRINT_INPUT_ERROR("Heat-hybrid damping parameter should be a number.");
    }
    if (coupling_[n] < 1.0) {
      PRINT_INPUT_ERROR("Heat-hybrid damping parameter should >= 1.");
    }
    ++idx;
  }

  if (idx >= num_param || !is_valid_real(tokens[idx], &delta_temperature)) {
    PRINT_INPUT_ERROR("Temperature difference should be a number.");
  }
  if (delta_temperature >= temperature || delta_temperature <= -temperature) {
    PRINT_INPUT_ERROR("|Temperature difference| is too large.");
  }
  ++idx;

  label_.resize(num_thermostats_);
  for (int n = 0; n < num_thermostats_; ++n) {
    if (idx >= num_param || !is_valid_int(tokens[idx], &label_[n])) {
      PRINT_INPUT_ERROR("Group ID for thermostat should be an integer.");
    }
    ++idx;
  }

  if (group.empty()) {
    PRINT_INPUT_ERROR("Cannot heat/cold without grouping method.");
  }
  for (int n = 0; n < num_thermostats_; ++n) {
    if (label_[n] < 0 || label_[n] >= group[0].number) {
      PRINT_INPUT_ERROR("Group ID for heat thermostat is out of range.");
    }
    if (group[0].cpu_size[label_[n]] <= 0) {
      PRINT_INPUT_ERROR("Heat thermostat group cannot be empty.");
    }
  }
  for (int i = 0; i < num_thermostats_; ++i) {
    for (int j = i + 1; j < num_thermostats_; ++j) {
      if (label_[i] == label_[j]) {
        PRINT_INPUT_ERROR("Heat thermostats must use different groups.");
      }
    }
  }

  printf("Integrate with hybrid heating and cooling for this run.\n");
  printf("    Number of thermostats: %d\n", num_thermostats_);
  for (int n = 0; n < num_thermostats_; ++n) {
    printf(
      "    Thermostat %d: %s, group %d, tau = %g time_step, T = %g K\n",
      n + 1,
      thermostat_type_[n] == 0 ? "NHC" : "Langevin",
      label_[n],
      coupling_[n],
      target_temperature(n));
  }
  printf("    Average temperature: %g K\n", temperature);
  printf("    Delta T: %g K\n", delta_temperature);
  printf("    Hot thermostat (T = %g K) is group %d\n", temperature + delta_temperature, label_[0]);
  for (int n = 1; n < num_thermostats_; ++n) {
    printf(
      "    Cold thermostat %d (T = %g K) is group %d\n",
      n,
      temperature - delta_temperature,
      label_[n]);
  }
}

void Ensemble_Heat_Hybrid::initialize_run(
  const double time_step, Atom&, Box&, const std::vector<Group>& group)
{
  size_.resize(num_thermostats_);
  for (int i = 0; i < num_thermostats_; ++i) {
    size_[i] = group[0].cpu_size[label_[i]];
  }

  // Resize vectors
  c1_.resize(num_thermostats_);
  c2_.resize(num_thermostats_);
  local_states_.resize(num_thermostats_);
  nhc_labels_.clear();
  energy_transferred_n.resize(num_thermostats_, 0.0);

  // Resize NHC arrays
  pos_nhc_.resize(num_thermostats_ * NOSE_HOOVER_CHAIN_LENGTH);
  vel_nhc_.resize(num_thermostats_ * NOSE_HOOVER_CHAIN_LENGTH);
  mas_nhc_.resize(num_thermostats_ * NOSE_HOOVER_CHAIN_LENGTH);

  for (int i = 0; i < num_thermostats_; i++) {
    double target = target_temperature(i);
    if (thermostat_type_[i] == 0) {
      has_nhc_ = true;
      nhc_labels_.push_back(label_[i]);
      initialize_nhc(
        NOSE_HOOVER_CHAIN_LENGTH,
        get_nhc_pos(i),
        get_nhc_vel(i),
        get_nhc_mas(i),
        K_B * target,
        (double)DIM * size_[i],
        time_step * coupling_[i]);
    } else {
      has_lan_ = true;
      c1_[i] = exp(-0.5 / coupling_[i]);
      c2_[i] = sqrt((1.0 - c1_[i] * c1_[i]) * K_B * target);
      local_states_[i].initialize_group(multigpu_, group[0], label_[i]);
    }
  }

  initialize_group_kinetic_energy_workspace(group[0].number);
  if (has_nhc_) {
    initialize_group_com_velocity_workspace(group[0].number);
    nhc_factors_.resize(nhc_labels_.size());
    if (!multigpu_) {
      gpu_nhc_labels_.resize(nhc_labels_.size());
      gpu_nhc_factors_.resize(nhc_factors_.size());
      gpu_nhc_labels_.copy_from_host(nhc_labels_.data());
    }
  }
}

double Ensemble_Heat_Hybrid::target_temperature(int index) const
{
  return temperature + ((index == 0) ? delta_temperature : -delta_temperature);
}

double* Ensemble_Heat_Hybrid::get_nhc_pos(int index)
{
  return pos_nhc_.data() + index * NOSE_HOOVER_CHAIN_LENGTH;
}

double* Ensemble_Heat_Hybrid::get_nhc_vel(int index)
{
  return vel_nhc_.data() + index * NOSE_HOOVER_CHAIN_LENGTH;
}

double* Ensemble_Heat_Hybrid::get_nhc_mas(int index)
{
  return mas_nhc_.data() + index * NOSE_HOOVER_CHAIN_LENGTH;
}

void Ensemble_Heat_Hybrid::integrate_heat_hybrid_half(
  double time_step, const std::vector<Group>& group, Atom& atom)
{
  if (has_nhc_) {
    const double* ek2 = group_kinetic_energies(group, atom);
    int nhc_index = 0;
    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 0) {
        double* pos_eta = get_nhc_pos(i);
        double* vel_eta = get_nhc_vel(i);
        double* mas_eta = get_nhc_mas(i);
        double kT = K_B * target_temperature(i);
        double dN = (double)DIM * size_[i];
        double factor = nhc(
          NOSE_HOOVER_CHAIN_LENGTH,
          pos_eta,
          vel_eta,
          mas_eta,
          ek2[label_[i]],
          kT,
          dN,
          time_step * 0.5);
        energy_transferred_n[i] += ek2[label_[i]] * 0.5 * (1.0 - factor * factor);
        nhc_factors_[nhc_index++] = factor;
      }
    }

    scale_velocity_groups(group[0], atom);
  }

  if (has_lan_) {
    if (multigpu_) {
      for (int i = 0; i < num_thermostats_; ++i) {
        if (thermostat_type_[i] == 1)
          energy_transferred_n[i] +=
            local_states_[i].apply_group(*multigpu_, label_[i], c1_[i], c2_[i]);
      }
      return;
    }
    std::vector<double>& ek2 = group_kinetic_energy_cpu_;
    GPU_Vector<double>& ke = group_kinetic_energy_;

    Langevin_State::measure_groups(atom, group[0], ke.data());

    ke.copy_to_host(ek2.data());
    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 1) {
        energy_transferred_n[i] += ek2[label_[i]] * 0.5;
      }
    }

    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 1) {
        local_states_[i].apply_group(atom, group[0], label_[i], c1_[i], c2_[i]);
      }
    }

    Langevin_State::measure_groups(atom, group[0], ke.data());

    ke.copy_to_host(ek2.data());
    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 1) {
        energy_transferred_n[i] -= ek2[label_[i]] * 0.5;
      }
    }
  }
}

void Ensemble_Heat_Hybrid::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box&,
  Atom& atom,
  GPU_Vector<double>&)
{
  integrate_heat_hybrid_half(time_step, group, atom);
  velocity_verlet(true, time_step, group, atom);
}

void Ensemble_Heat_Hybrid::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box&,
  Atom& atom,
  GPU_Vector<double>&,
  Force&)
{
  velocity_verlet(false, time_step, group, atom);
  integrate_heat_hybrid_half(time_step, group, atom);
}
