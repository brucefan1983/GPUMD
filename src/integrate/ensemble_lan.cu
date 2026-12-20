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

void Langevin_State::initialize(
  MultiGPU& multi, int seed, const Group* group, int label, int grouping_method)
{
  Ensemble_Atom_State<gpurandState>::initialize(multi, label, grouping_method);
  workspace_.resize(multi.number_of_partitions());
  std::vector<int> rank;
  if (group) {
    rank.resize(multi.number_of_atoms());
    for (int i = 0; i < group->cpu_size[label]; ++i)
      rank[group->cpu_contents[group->cpu_size_sum[label] + i]] = i;
  }
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    const int n = ids(p).size();
    if (!n)
      continue;
    auto& part = multi.partition(p);
    gpu_detail::Device_Guard guard(part.device_id);
    GPU_Vector<int> sequence;
    if (group) {
      std::vector<int> local(n);
      for (int i = 0; i < n; ++i)
        local[i] = rank[ids(p)[i]];
      sequence.resize(n);
      sequence.copy_from_host(local.data());
      CHECK(gpuStreamSynchronize(nullptr));
    }
    initialize_curand_states<<<(n + 127) / 128, 128, 0, part.stream.get()>>>(
      data(p), n, seed, group ? sequence.data() : part.global_id.data());
    GPU_CHECK_KERNEL
    if (group)
      part.stream.synchronize();
  }
}

GPU_Vector<double>& Langevin_State::workspace(int p, int size)
{
  auto& buffer = workspace_[p];
  if (buffer.size() < static_cast<size_t>(size))
    buffer.resize(size);
  return buffer;
}

void Langevin_State::apply(MultiGPU& multi, double c1, double c2)
{
  update(multi);
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto* v = part.atom.velocity_per_atom.data();
    const auto* mass = part.atom.mass.data();
    const auto stream = part.stream.get();
    gpu_langevin<<<(n + 127) / 128, 128, 0, stream>>>(
      data(p), n, c1, c2, mass, v, v + n, v + 2 * n);
    GPU_CHECK_KERNEL
  }
  remove_momentum(multi);
}

void Langevin_State::remove_momentum(MultiGPU& multi)
{
  workspace_.resize(multi.number_of_partitions());
  double totals[4] = {};
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto& buffer = workspace(p, 4);
    auto* v = part.atom.velocity_per_atom.data();
    const auto* mass = part.atom.mass.data();
    const auto stream = part.stream.get();
    gpu_find_momentum<<<4, 1024, 0, stream>>>(n, mass, v, v + n, v + 2 * n, buffer.data());
    GPU_CHECK_KERNEL
    part.stream.synchronize();
    double local[4];
    buffer.copy_to_host(local, 4);
    for (int i = 0; i < 4; ++i)
      totals[i] += local[i];
  }
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    const int n = part.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    auto* v = part.atom.velocity_per_atom.data();
    auto& buffer = workspace_[p];
    buffer.copy_from_host(totals, 4);
    CHECK(gpuStreamSynchronize(nullptr));
    gpu_correct_momentum<<<(n + 127) / 128, 128, 0, part.stream.get()>>>(
      n, v, v + n, v + 2 * n, buffer.data());
    GPU_CHECK_KERNEL
  }
}

double Langevin_State::apply_group(MultiGPU& multi, int label, double c1, double c2)
{
  update(multi);
  double transferred = 0.0;
  for (int p = 0; p < multi.number_of_partitions(); ++p) {
    auto& part = multi.partition(p);
    const auto& group = part.group[0];
    const int count = group.cpu_size[label];
    if (!count)
      continue;
    gpu_detail::Device_Guard guard(part.device_id);
    const int n = part.atom.number_of_atoms;
    auto* v = part.atom.velocity_per_atom.data();
    const auto* mass = part.atom.mass.data();
    const auto stream = part.stream.get();
    auto& ke = workspace(p, 2);
    const int* size = group.size.data() + label;
    const int* offset = group.size_sum.data() + label;
    const int* contents = group.contents.data();
    find_ke<<<1, 512, 0, stream>>>(size, offset, contents, mass, v, v + n, v + 2 * n, ke.data());
    GPU_CHECK_KERNEL
    gpu_langevin<<<(count + 127) / 128, 128, 0, stream>>>(
      data(p), count, group.cpu_size_sum[label], contents, c1, c2, mass, v, v + n, v + 2 * n);
    GPU_CHECK_KERNEL
    find_ke<<<1, 512, 0, stream>>>(
      size, offset, contents, mass, v, v + n, v + 2 * n, ke.data() + 1);
    GPU_CHECK_KERNEL
    part.stream.synchronize();
    double local[2];
    ke.copy_to_host(local, 2);
    transferred += 0.5 * (local[0] - local[1]);
  }
  return transferred;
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
    if (multigpu_) {
      local_states_.initialize(*multigpu_, rand());
      return;
    }
    const int number_of_atoms = atom.number_of_atoms;
    curand_states_.resize(number_of_atoms);
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
    GPU_CHECK_KERNEL
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  if (run_mode_ == RunMode::HEAT_REGION) {
    if (multigpu_) {
      local_states_.initialize(*multigpu_, rand());
      return;
    }
    const int number_of_atoms = atom.number_of_atoms;
    curand_states_.resize(number_of_atoms);
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
    GPU_CHECK_KERNEL
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    // Four totals followed by the block partial sums, before and after thermostatting.
    initialize_group_kinetic_energy_workspace(4 + 4 * number_of_blocks);
    return;
  }

  initialize_heat_groups(group);
}

void Ensemble_LAN::initialize_heat_groups(const std::vector<Group>& group)
{
  if (multigpu_) {
    local_source_.initialize(*multigpu_, rand(), &group[0], source);
    local_sink_.initialize(*multigpu_, rand(), &group[0], sink);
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
  initialize_group_kinetic_energy_workspace(2 * group[0].number);
}

// wrapper of the global Langevin thermostatting kernels
void Ensemble_LAN::integrate_nvt_lan_half(
  const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();

  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature); // target temperature might change linearly

  if (multigpu_) {
    local_states_.apply(*multigpu_, c1_, c2_);
    return;
  }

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
  if (multigpu_) {
    energy_transferred[0] += local_source_.apply_group(*multigpu_, source, c1_, c2_source_);
    energy_transferred[1] += local_sink_.apply_group(*multigpu_, sink, c1_, c2_sink_);
    return;
  }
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

void Ensemble_LAN::integrate_heat_lan_region_half(const Box& box, Atom& atom)
{
  local_states_.update(multigpu_);
  for (int p = 0; p < partition_count(); ++p) {
    Local local(multigpu_, p, atom);
    const int number_of_atoms = local.atom.number_of_atoms;
    if (!number_of_atoms)
      continue;
    const auto& position_per_atom = local.atom.position_per_atom;
    const auto& mass = local.atom.mass;
    auto& velocity_per_atom = local.atom.velocity_per_atom;
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    const dim3 grid_size(number_of_blocks, 2);
    double ek2[4];
    auto& ke =
      multigpu_ ? local_states_.workspace(p, 4 + 4 * number_of_blocks) : group_kinetic_energy_;
    auto* states = multigpu_ ? local_states_.data(p) : curand_states_.data();
    find_ke_region<<<grid_size, 512, 0, local.stream>>>(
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

    gpu_langevin_region<<<(number_of_atoms - 1) / 128 + 1, 128, 0, local.stream>>>(
      states,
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

    find_ke_region<<<grid_size, 512, 0, local.stream>>>(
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

    sum_ke_region<<<4, 512, 0, local.stream>>>(number_of_blocks, ke.data() + 4, ke.data());
    GPU_CHECK_KERNEL

    if (local.stream)
      CHECK(gpuStreamSynchronize(local.stream));
    ke.copy_to_host(ek2, 4);
    energy_transferred[0] += ek2[0] * 0.5;
    energy_transferred[1] += ek2[1] * 0.5;
    energy_transferred[0] -= ek2[2] * 0.5;
    energy_transferred[1] -= ek2[3] * 0.5;
  }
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
    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom);
  } else if (use_region_) {
    integrate_heat_lan_region_half(box, atom);
  } else {
    integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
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
    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom);

    find_thermo(box.get_volume(), group, atom, thermo);
  } else if (use_region_) {
    integrate_heat_lan_region_half(box, atom);
  } else {
    integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
  }
}
