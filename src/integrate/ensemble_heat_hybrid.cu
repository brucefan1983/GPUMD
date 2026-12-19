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
#include "langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#define DIM 3

static double nhc(
  int M,
  double* pos_eta,
  double* vel_eta,
  double* mas_eta,
  double Ek2,
  double kT,
  double dN,
  double dt2_particle)
{
  int n_sy = 7;
  int n_respa = 4;
  const double w[7] = {
    0.784513610477560,
    0.235573213359357,
    -1.17767998417887,
    1.31518632068391,
    -1.17767998417887,
    0.235573213359357,
    0.784513610477560};

  double factor = 1.0;

  for (int n1 = 0; n1 < n_sy; n1++) {
    double dt2 = dt2_particle * w[n1] / n_respa;
    double dt4 = dt2 * 0.5;
    double dt8 = dt4 * 0.5;
    for (int n2 = 0; n2 < n_respa; n2++) {
      double G = vel_eta[M - 2] * vel_eta[M - 2] / mas_eta[M - 2] - kT;
      vel_eta[M - 1] += dt4 * G;

      for (int m = M - 2; m >= 0; m--) {
        double tmp = exp(-dt8 * vel_eta[m + 1] / mas_eta[m + 1]);
        if (m == 0) {
          G = Ek2 - dN * kT;
        } else {
          G = vel_eta[m - 1] * vel_eta[m - 1] / mas_eta[m - 1] - kT;
        }
        vel_eta[m] = tmp * (tmp * vel_eta[m] + dt4 * G);
      }

      for (int m = M - 1; m >= 0; m--) {
        pos_eta[m] += dt2 * vel_eta[m] / mas_eta[m];
      }

      double factor_local = exp(-dt2 * vel_eta[0] / mas_eta[0]);
      Ek2 *= factor_local * factor_local;
      factor *= factor_local;

      for (int m = 0; m < M - 1; m++) {
        double tmp = exp(-dt8 * vel_eta[m + 1] / mas_eta[m + 1]);
        if (m == 0) {
          G = Ek2 - dN * kT;
        } else {
          G = vel_eta[m - 1] * vel_eta[m - 1] / mas_eta[m - 1] - kT;
        }
        vel_eta[m] = tmp * (tmp * vel_eta[m] + dt4 * G);
      }

      G = vel_eta[M - 2] * vel_eta[M - 2] / mas_eta[M - 2] - kT;
      vel_eta[M - 1] += dt4 * G;
    }
  }
  return factor;
}

static __global__ void gpu_scale_velocity_n_groups(
  const int number_of_particles,
  const int num_groups,
  const int* g_group_labels, // Array of group labels to scale
  const double* g_factors,   // Array of scaling factors (one per group)
  const int* g_atom_label,
  const double* g_vcx,
  const double* g_vcy,
  const double* g_vcz,
  const double* g_ke,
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

void Ensemble_Heat_Hybrid::scale_velocity_groups(
  const GPU_Vector<double>& factors,
  const GPU_Vector<int>& labels,
  const double* vcx,
  const double* vcy,
  const double* vcz,
  const double* ke,
  const std::vector<Group>& group,
  GPU_Vector<double>& velocity_per_atom)
{
  if (multigpu_) {
    for (size_t i = 0; i < nhc_labels_.size(); ++i)
      scale_group(nhc_labels_[i], nhc_factors_[i]);
    return;
  }
  const int number_of_atoms = velocity_per_atom.size() / 3;
  const int num_groups = factors.size();

  if (num_groups == 0)
    return;

  gpu_scale_velocity_n_groups<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    num_groups,
    labels.data(),
    factors.data(),
    group[0].label.data(),
    vcx,
    vcy,
    vcz,
    ke,
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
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
  offset_.resize(num_thermostats_);
  for (int i = 0; i < num_thermostats_; ++i) {
    size_[i] = group[0].cpu_size[label_[i]];
    offset_[i] = group[0].cpu_size_sum[label_[i]];
  }

  // Resize vectors
  c1_.resize(num_thermostats_);
  c2_.resize(num_thermostats_);
  if (multigpu_)
    local_states_.resize(num_thermostats_);
  else
    curand_states_.resize(num_thermostats_);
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
      double* pos_eta = get_nhc_pos(i);
      double* vel_eta = get_nhc_vel(i);
      double* mas_eta = get_nhc_mas(i);
      double tau = time_step * coupling_[i];
      for (int m = 0; m < NOSE_HOOVER_CHAIN_LENGTH; m++) {
        pos_eta[m] = 0.0;
        vel_eta[m] = (m % 2 == 0) ? 1.0 : -1.0;
        mas_eta[m] = K_B * target * tau * tau;
      }
      mas_eta[0] *= DIM * size_[i];
    } else {
      has_lan_ = true;
      c1_[i] = exp(-0.5 / coupling_[i]);
      c2_[i] = sqrt((1.0 - c1_[i] * c1_[i]) * K_B * target);
      if (multigpu_) {
        local_states_[i].initialize(*multigpu_, rand(), &group[0], label_[i]);
        continue;
      }
      curand_states_[i].resize(size_[i]);
      initialize_curand_states<<<(size_[i] - 1) / 128 + 1, 128>>>(
        curand_states_[i].data(), size_[i], rand());
      GPU_CHECK_KERNEL
    }
  }

  initialize_group_kinetic_energy_workspace(group[0].number);
  if (has_nhc_) {
    initialize_group_com_velocity_workspace(group[0].number);
    nhc_factors_.resize(nhc_labels_.size());
    gpu_nhc_labels_.resize(nhc_labels_.size());
    gpu_nhc_factors_.resize(nhc_factors_.size());
    gpu_nhc_labels_.copy_from_host(nhc_labels_.data());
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
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  const int number_of_groups = group[0].number;

  if (has_nhc_) {
    std::vector<double>& ek2 = group_kinetic_energy_cpu_;
    GPU_Vector<double>& vcx = group_com_velocity_x_;
    GPU_Vector<double>& vcy = group_com_velocity_y_;
    GPU_Vector<double>& vcz = group_com_velocity_z_;
    GPU_Vector<double>& ke = group_kinetic_energy_;

    find_vc_and_ke(group, mass, velocity_per_atom, vcx.data(), vcy.data(), vcz.data(), ke.data());
    ke.copy_to_host(ek2.data());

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

    gpu_nhc_factors_.copy_from_host(nhc_factors_.data());
    scale_velocity_groups(
      gpu_nhc_factors_,
      gpu_nhc_labels_,
      vcx.data(),
      vcy.data(),
      vcz.data(),
      ke.data(),
      group,
      velocity_per_atom);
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

    find_ke<<<number_of_groups, 512>>>(
      group[0].size.data(),
      group[0].size_sum.data(),
      group[0].contents.data(),
      mass.data(),
      velocity_per_atom.data(),
      velocity_per_atom.data() + number_of_atoms,
      velocity_per_atom.data() + 2 * number_of_atoms,
      ke.data());
    GPU_CHECK_KERNEL

    ke.copy_to_host(ek2.data());
    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 1) {
        energy_transferred_n[i] += ek2[label_[i]] * 0.5;
      }
    }

    for (int i = 0; i < num_thermostats_; i++) {
      if (thermostat_type_[i] == 1) {
        gpu_langevin<<<(size_[i] - 1) / 128 + 1, 128>>>(
          curand_states_[i].data(),
          size_[i],
          offset_[i],
          group[0].contents.data(),
          c1_[i],
          c2_[i],
          mass.data(),
          velocity_per_atom.data(),
          velocity_per_atom.data() + number_of_atoms,
          velocity_per_atom.data() + 2 * number_of_atoms);
        GPU_CHECK_KERNEL
      }
    }

    find_ke<<<number_of_groups, 512>>>(
      group[0].size.data(),
      group[0].size_sum.data(),
      group[0].contents.data(),
      mass.data(),
      velocity_per_atom.data(),
      velocity_per_atom.data() + number_of_atoms,
      velocity_per_atom.data() + 2 * number_of_atoms,
      ke.data());
    GPU_CHECK_KERNEL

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
  integrate_heat_hybrid_half(time_step, group, atom.mass, atom.velocity_per_atom);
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
  integrate_heat_hybrid_half(time_step, group, atom.mass, atom.velocity_per_atom);
}
