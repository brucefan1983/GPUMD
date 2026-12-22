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

void Langevin_State::initialize(int n, int seed)
{
  states_.resize(n);
  if (n > 0) {
    initialize_curand_states<<<(n - 1) / 128 + 1, 128>>>(states_.data(), n, seed);
    GPU_CHECK_KERNEL
  }
}

void Langevin_State::apply(Atom& atom, double c1, double c2)
{
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_langevin<<<(n - 1) / 128 + 1, 128>>>(
    states_.data(), n, c1, c2, atom.mass.data(), v, v + n, v + 2 * n);
  GPU_CHECK_KERNEL
  remove_momentum(atom);
}

void Langevin_State::remove_momentum(Atom& atom)
{
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_find_momentum<<<4, 1024>>>(n, atom.mass.data(), v, v + n, v + 2 * n);
  GPU_CHECK_KERNEL
  gpu_correct_momentum<<<(n - 1) / 128 + 1, 128>>>(n, v, v + n, v + 2 * n);
  GPU_CHECK_KERNEL
}

void Langevin_State::measure_groups(const Atom& atom, const Group& group, double* ke)
{
  const int n = atom.number_of_atoms;
  const auto* v = atom.velocity_per_atom.data();
  find_ke<<<group.number, 512>>>(
    group.size.data(),
    group.size_sum.data(),
    group.contents.data(),
    atom.mass.data(),
    v,
    v + n,
    v + 2 * n,
    ke);
  GPU_CHECK_KERNEL
}

void Langevin_State::apply_group(Atom& atom, const Group& group, int label, double c1, double c2)
{
  const int count = group.cpu_size[label];
  if (!count)
    return;
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_langevin<<<(count - 1) / 128 + 1, 128>>>(
    states_.data(),
    count,
    group.cpu_size_sum[label],
    group.contents.data(),
    c1,
    c2,
    atom.mass.data(),
    v,
    v + n,
    v + 2 * n);
  GPU_CHECK_KERNEL
}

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
    if (!is_valid_real(tokens[5 + i], &source_region_.bounds[i])) {
      PRINT_INPUT_ERROR("Heat source region bounds should be numbers.");
    }
    if (!is_valid_real(tokens[11 + i], &sink_region_.bounds[i])) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be numbers.");
    }
  }
  for (int d = 0; d < 3; ++d) {
    int i = 2 * d;
    if (!(source_region_.bounds[i] >= 0.0 && source_region_.bounds[i] <= 1.0 &&
          source_region_.bounds[i + 1] >= 0.0 && source_region_.bounds[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat source region bounds should be in [0, 1].");
    }
    if (!(sink_region_.bounds[i] >= 0.0 && sink_region_.bounds[i] <= 1.0 &&
          sink_region_.bounds[i + 1] >= 0.0 && sink_region_.bounds[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be in [0, 1].");
    }
    if (source_region_.bounds[i] >= source_region_.bounds[i + 1]) {
      PRINT_INPUT_ERROR("Heat source region minimum should be smaller than maximum.");
    }
    if (sink_region_.bounds[i] >= sink_region_.bounds[i + 1]) {
      PRINT_INPUT_ERROR("Heat sink region minimum should be smaller than maximum.");
    }
  }
  if (
    source_region_.bounds[0] < sink_region_.bounds[1] &&
    sink_region_.bounds[0] < source_region_.bounds[1] &&
    source_region_.bounds[2] < sink_region_.bounds[3] &&
    sink_region_.bounds[2] < source_region_.bounds[3] &&
    source_region_.bounds[4] < sink_region_.bounds[5] &&
    sink_region_.bounds[4] < source_region_.bounds[5]) {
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
      source_region_.bounds[0],
      source_region_.bounds[1],
      source_region_.bounds[2],
      source_region_.bounds[3],
      source_region_.bounds[4],
      source_region_.bounds[5]);
    printf(
      "    heat sink fractional region is [%g, %g) [%g, %g) [%g, %g).\n",
      sink_region_.bounds[0],
      sink_region_.bounds[1],
      sink_region_.bounds[2],
      sink_region_.bounds[3],
      sink_region_.bounds[4],
      sink_region_.bounds[5]);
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
    local_states_.initialize(atom.number_of_atoms, rand());
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  if (run_mode_ == RunMode::HEAT_REGION) {
    energy_transferred[0] = 0.0;
    energy_transferred[1] = 0.0;
    const int number_of_atoms = atom.number_of_atoms;
    local_states_.initialize(number_of_atoms, rand());
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    // Four totals followed by the block partial sums, before and after thermostatting.
    initialize_group_kinetic_energy_workspace(4 + 4 * number_of_blocks);
    return;
  }

  initialize_heat_groups(group);
}

void Ensemble_LAN::initialize_heat_groups(const std::vector<Group>& group)
{
  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  local_source_.initialize(group[0].cpu_size[source], rand());
  local_sink_.initialize(group[0].cpu_size[sink], rand());
  initialize_group_kinetic_energy_workspace(2 * group[0].number);
}

void Ensemble_LAN::integrate_nvt_lan_half(Atom& atom)
{
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
  local_states_.apply(atom, c1_, c2_);
}

void Ensemble_LAN::integrate_heat_lan_half(const std::vector<Group>& group, Atom& atom)
{
  const int Ng = group[0].number;
  auto& ek2 = group_kinetic_energy_cpu_;
  auto& ke = group_kinetic_energy_;
  Langevin_State::measure_groups(atom, group[0], ke.data());
  local_source_.apply_group(atom, group[0], source, c1_, c2_source_);
  local_sink_.apply_group(atom, group[0], sink, c1_, c2_sink_);
  Langevin_State::measure_groups(atom, group[0], ke.data() + Ng);
  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[source] * 0.5;
  energy_transferred[1] += ek2[sink] * 0.5;
  energy_transferred[0] -= ek2[Ng + source] * 0.5;
  energy_transferred[1] -= ek2[Ng + sink] * 0.5;
}

void Ensemble_LAN::integrate_heat_lan_region_half(const Box& box, Atom& atom)
{
  const int n = atom.number_of_atoms;
  const int blocks = (n - 1) / 512 + 1;
  const dim3 grid(blocks, 2);
  const auto* x = atom.position_per_atom.data();
  auto* v = atom.velocity_per_atom.data();
  const auto* mass = atom.mass.data();
  auto& ke = group_kinetic_energy_;
  auto& ek2 = group_kinetic_energy_cpu_;
  find_ke_region<<<grid, 512>>>(
    n,
    box,
    source_region_,
    sink_region_,
    x,
    x + n,
    x + 2 * n,
    mass,
    v,
    v + n,
    v + 2 * n,
    ke.data() + 4);
  GPU_CHECK_KERNEL
  gpu_langevin_region<<<(n - 1) / 128 + 1, 128>>>(
    local_states_.data(),
    n,
    box,
    source_region_,
    sink_region_,
    c1_,
    c2_source_,
    c2_sink_,
    x,
    x + n,
    x + 2 * n,
    mass,
    v,
    v + n,
    v + 2 * n);
  GPU_CHECK_KERNEL
  find_ke_region<<<grid, 512>>>(
    n,
    box,
    source_region_,
    sink_region_,
    x,
    x + n,
    x + 2 * n,
    mass,
    v,
    v + n,
    v + 2 * n,
    ke.data() + 4 + 2 * blocks);
  GPU_CHECK_KERNEL
  sum_ke_region<<<4, 512>>>(blocks, ke.data() + 4, ke.data());
  GPU_CHECK_KERNEL
  ke.copy_to_host(ek2.data(), 4);
  energy_transferred[0] += ek2[0] * 0.5;
  energy_transferred[1] += ek2[1] * 0.5;
  energy_transferred[0] -= ek2[2] * 0.5;
  energy_transferred[1] -= ek2[3] * 0.5;
}

void Ensemble_LAN::compute1(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>&)
{
  if (type == EnsembleType::NVT_LAN) {
    integrate_nvt_lan_half(atom);
  } else if (use_region_) {
    integrate_heat_lan_region_half(box, atom);
  } else {
    integrate_heat_lan_half(group, atom);
  }

  velocity_verlet(true, time_step, group, atom);
}

void Ensemble_LAN::compute2(
  const double time_step,
  const int,
  const int,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force&)
{
  velocity_verlet(false, time_step, group, atom);

  if (type == EnsembleType::NVT_LAN) {
    integrate_nvt_lan_half(atom);

    find_thermo(box.get_volume(), group, atom, thermo);
  } else if (use_region_) {
    integrate_heat_lan_region_half(box, atom);
  } else {
    integrate_heat_lan_half(group, atom);
  }
}
