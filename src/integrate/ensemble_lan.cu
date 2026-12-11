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

/*----------------------------------------------------------------------------80
The Bussi-Parrinello integrator of the Langevin thermostat:
[1] G. Bussi and M. Parrinello, Phys. Rev. E 75, 056707 (2007).

Major contributors:
  Zheyong Fan: Initial implementation.
  Jia Sun: Faster region-based Langevin heat baths.
------------------------------------------------------------------------------*/

#include "ensemble_lan.cuh"
#include "langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>

Ensemble_LAN::Ensemble_LAN() = default;

Ensemble_LAN::Ensemble_LAN(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
}

void Ensemble_LAN::parse_heat_groups(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  if (!is_valid_int(tokens[5], &source)) {
    PRINT_INPUT_ERROR("Group ID for heat source should be an integer.");
  }
  if (!is_valid_int(tokens[6], &sink)) {
    PRINT_INPUT_ERROR("Group ID for heat sink should be an integer.");
  }
  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot heat/cold without grouping method.");
  }
  if (source == sink) {
    PRINT_INPUT_ERROR("Source and sink cannot be the same group.");
  }
  if (source < 0) {
    PRINT_INPUT_ERROR("Group ID for heat source should >= 0.");
  }
  if (source >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat source should < #groups.");
  }
  if (sink < 0) {
    PRINT_INPUT_ERROR("Group ID for heat sink should >= 0.");
  }
  if (sink >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat sink should < #groups.");
  }
}

void Ensemble_LAN::parse_heat_regions(const std::vector<std::string>& tokens)
{
  for (int i = 0; i < 6; ++i) {
    if (!is_valid_real(tokens[5 + i], &source_region_[i])) {
      PRINT_INPUT_ERROR("Heat source region bounds should be numbers.");
    }
    if (!is_valid_real(tokens[11 + i], &sink_region_[i])) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be numbers.");
    }
  }
  for (int d = 0; d < 3; ++d) {
    int i = 2 * d;
    if (!(source_region_[i] >= 0.0 && source_region_[i] <= 1.0 && source_region_[i + 1] >= 0.0 &&
          source_region_[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat source region bounds should be in [0, 1].");
    }
    if (!(sink_region_[i] >= 0.0 && sink_region_[i] <= 1.0 && sink_region_[i + 1] >= 0.0 &&
          sink_region_[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be in [0, 1].");
    }
    if (source_region_[i] >= source_region_[i + 1]) {
      PRINT_INPUT_ERROR("Heat source region minimum should be smaller than maximum.");
    }
    if (sink_region_[i] >= sink_region_[i + 1]) {
      PRINT_INPUT_ERROR("Heat sink region minimum should be smaller than maximum.");
    }
  }
  if (
    source_region_[0] < sink_region_[1] && sink_region_[0] < source_region_[1] &&
    source_region_[2] < sink_region_[3] && sink_region_[2] < source_region_[3] &&
    source_region_[4] < sink_region_[5] && sink_region_[4] < source_region_[5]) {
    PRINT_INPUT_ERROR("Heat source and sink regions cannot overlap.");
  }
}

void Ensemble_LAN::parse(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (tokens[1] == "nvt_lan") {
    type = EnsembleType::NVT_LAN;
    run_mode_ = RunMode::NVT;
    if (num_param != 5) {
      PRINT_INPUT_ERROR("ensemble nvt_lan should have 3 parameters.");
    }

    if (!is_valid_real(tokens[2], &temperature1_)) {
      PRINT_INPUT_ERROR("Initial temperature should be a number.");
    }
    if (temperature1_ <= 0.0) {
      PRINT_INPUT_ERROR("Initial temperature should > 0.");
    }
    if (!is_valid_real(tokens[3], &temperature2_)) {
      PRINT_INPUT_ERROR("Final temperature should be a number.");
    }
    if (temperature2_ <= 0.0) {
      PRINT_INPUT_ERROR("Final temperature should > 0.");
    }
    temperature = temperature1_;
    if (!is_valid_real(tokens[4], &temperature_coupling)) {
      PRINT_INPUT_ERROR("Temperature coupling should be a number.");
    }
    if (temperature_coupling < 1.0) {
      PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
    }

    printf("Use NVT ensemble for this run.\n");
    printf("    choose the Langevin method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    return;
  }

  if (tokens[1] != "heat_lan") {
    PRINT_INPUT_ERROR("Invalid Langevin ensemble type.");
  }
  type = EnsembleType::HEAT_LAN;
  if (num_param != 7 && num_param != 17) {
    PRINT_INPUT_ERROR("ensemble heat_lan should have 5 or 15 parameters.");
  }
  use_region_ = num_param == 17;
  run_mode_ = use_region_ ? RunMode::HEAT_REGION : RunMode::HEAT_GROUP;

  if (!is_valid_real(tokens[2], &temperature)) {
    PRINT_INPUT_ERROR("Temperature should be a number.");
  }
  if (temperature <= 0.0) {
    PRINT_INPUT_ERROR("Temperature should > 0.");
  }
  if (!is_valid_real(tokens[3], &temperature_coupling)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (temperature_coupling < 1.0) {
    PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
  }
  if (!is_valid_real(tokens[4], &delta_temperature)) {
    PRINT_INPUT_ERROR("Temperature difference should be a number.");
  }
  if (delta_temperature >= temperature || delta_temperature <= -temperature) {
    PRINT_INPUT_ERROR("|Temperature difference| is too large.");
  }

  if (use_region_) {
    parse_heat_regions(tokens);
  } else {
    parse_heat_groups(tokens, group);
  }

  printf("Integrate with heating and cooling for this run.\n");
  printf("    choose the Langevin method.\n");
  printf("    average temperature is %g K.\n", temperature);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
  printf("    delta_T is %g K.\n", delta_temperature);
  printf("    T_hot is %g K.\n", temperature + delta_temperature);
  printf("    T_cold is %g K.\n", temperature - delta_temperature);
  if (use_region_) {
    printf(
      "    heat source fractional region is [%g, %g) [%g, %g) [%g, %g).\n",
      source_region_[0],
      source_region_[1],
      source_region_[2],
      source_region_[3],
      source_region_[4],
      source_region_[5]);
    printf(
      "    heat sink fractional region is [%g, %g) [%g, %g) [%g, %g).\n",
      sink_region_[0],
      sink_region_[1],
      sink_region_[2],
      sink_region_[3],
      sink_region_[4],
      sink_region_[5]);
  } else {
    printf("    heat source is group %d in grouping method 0.\n", source);
    printf("    heat sink is group %d in grouping method 0.\n", sink);
  }
}

double Ensemble_LAN::get_temperature1() const { return temperature1_; }

double Ensemble_LAN::get_temperature2() const { return temperature2_; }

void Ensemble_LAN::initialize_run(const double, Atom& atom, Box&, const std::vector<Group>& group)
{
  if (run_mode_ == RunMode::NONE) {
    return;
  }

  c1_ = exp(-0.5 / temperature_coupling);
  if (run_mode_ == RunMode::NVT) {
    c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
    const int number_of_atoms = atom.number_of_atoms;
    curand_states_.resize(number_of_atoms);
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
    GPU_CHECK_KERNEL
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  if (run_mode_ == RunMode::HEAT_REGION) {
    const int number_of_atoms = atom.number_of_atoms;
    curand_states_.resize(number_of_atoms);
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
    GPU_CHECK_KERNEL
    energy_transferred[0] = 0.0;
    energy_transferred[1] = 0.0;
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    // Four totals followed by the block partial sums, before and after thermostatting.
    initialize_group_kinetic_energy_workspace(4 + 4 * number_of_blocks);
    return;
  }

  N_source_ = group[0].cpu_size[source];
  N_sink_ = group[0].cpu_size[sink];
  offset_source_ = group[0].cpu_size_sum[source];
  offset_sink_ = group[0].cpu_size_sum[sink];
  curand_states_source_.resize(N_source_);
  curand_states_sink_.resize(N_sink_);
  int grid_size_source = (N_source_ - 1) / 128 + 1;
  int grid_size_sink = (N_sink_ - 1) / 128 + 1;
  initialize_curand_states<<<grid_size_source, 128>>>(
    curand_states_source_.data(), N_source_, rand());
  GPU_CHECK_KERNEL
  initialize_curand_states<<<grid_size_sink, 128>>>(curand_states_sink_.data(), N_sink_, rand());
  GPU_CHECK_KERNEL
  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  initialize_group_kinetic_energy_workspace(2 * group[0].number);
}

// wrapper of the global Langevin thermostatting kernels
void Ensemble_LAN::integrate_nvt_lan_half(
  const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();

  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature); // target temperature might change linearly

  gpu_langevin<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    curand_states_.data(),
    number_of_atoms,
    c1_,
    c2_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  remove_center_of_mass_velocity(mass, velocity_per_atom);
}

void Ensemble_LAN::remove_center_of_mass_velocity(
  const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  gpu_find_momentum<<<4, 1024>>>(
    number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_correct_momentum<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL
}

// wrapper of the local Langevin thermostatting kernels
void Ensemble_LAN::integrate_heat_lan_half(
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();

  const int Ng = group[0].number;
  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_source_ - 1) / 128 + 1, 128>>>(
    curand_states_source_.data(),
    N_source_,
    offset_source_,
    group[0].contents.data(),
    c1_,
    c2_source_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_sink_ - 1) / 128 + 1, 128>>>(
    curand_states_sink_.data(),
    N_sink_,
    offset_sink_,
    group[0].contents.data(),
    c1_,
    c2_sink_,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data() + Ng);
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[source] * 0.5;
  energy_transferred[1] += ek2[sink] * 0.5;
  energy_transferred[0] -= ek2[Ng + source] * 0.5;
  energy_transferred[1] -= ek2[Ng + sink] * 0.5;
}

void Ensemble_LAN::integrate_heat_lan_region_half(
  const Box& box,
  const GPU_Vector<double>& position_per_atom,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
  const dim3 grid_size(number_of_blocks, 2);
  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  find_ke_region<<<grid_size, 512>>>(
    number_of_atoms,
    box,
    source_region_[0],
    source_region_[1],
    source_region_[2],
    source_region_[3],
    source_region_[4],
    source_region_[5],
    sink_region_[0],
    sink_region_[1],
    sink_region_[2],
    sink_region_[3],
    sink_region_[4],
    sink_region_[5],
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data() + 4);
  GPU_CHECK_KERNEL

  gpu_langevin_region<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    curand_states_.data(),
    number_of_atoms,
    box,
    source_region_[0],
    source_region_[1],
    source_region_[2],
    source_region_[3],
    source_region_[4],
    source_region_[5],
    sink_region_[0],
    sink_region_[1],
    sink_region_[2],
    sink_region_[3],
    sink_region_[4],
    sink_region_[5],
    c1_,
    c2_source_,
    c2_sink_,
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke_region<<<grid_size, 512>>>(
    number_of_atoms,
    box,
    source_region_[0],
    source_region_[1],
    source_region_[2],
    source_region_[3],
    source_region_[4],
    source_region_[5],
    sink_region_[0],
    sink_region_[1],
    sink_region_[2],
    sink_region_[3],
    sink_region_[4],
    sink_region_[5],
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data() + 4 + 2 * number_of_blocks);
  GPU_CHECK_KERNEL

  sum_ke_region<<<4, 512>>>(number_of_blocks, ke.data() + 4, ke.data());
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data(), 4);
  energy_transferred[0] += ek2[0] * 0.5;
  energy_transferred[1] += ek2[1] * 0.5;
  energy_transferred[0] -= ek2[2] * 0.5;
  energy_transferred[1] -= ek2[3] * 0.5;
}

void Ensemble_LAN::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (type == EnsembleType::NVT_LAN) {
    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom);

    velocity_verlet(
      true,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  } else {
    if (use_region_) {
      integrate_heat_lan_region_half(
        box, atom.position_per_atom, atom.mass, atom.velocity_per_atom);
    } else {
      integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
    }

    velocity_verlet(
      true,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  }
}

void Ensemble_LAN::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (type == EnsembleType::NVT_LAN) {
    velocity_verlet(
      false,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);

    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom);

    find_thermo(
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      atom.virial_per_atom,
      thermo);
  } else {
    velocity_verlet(
      false,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);

    if (use_region_) {
      integrate_heat_lan_region_half(
        box, atom.position_per_atom, atom.mass, atom.velocity_per_atom);
    } else {
      integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
    }
  }
}
