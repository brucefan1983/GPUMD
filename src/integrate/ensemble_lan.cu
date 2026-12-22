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

void Langevin_State::initialize(MultiGPU* multi, int n, int seed)
{
  if (multi) {
    initialize_partitions(*multi, seed, nullptr, -1, 0);
    return;
  }
  Atom_State<gpurandState>::initialize(multi, n);
  if (n) {
    initialize_curand_states<<<(n + 127) / 128, 128>>>(data(0), n, seed);
    GPU_CHECK_KERNEL
  }
}

void Langevin_State::initialize_group(
  MultiGPU* multi, const Group& group, int label, int grouping_method)
{
  if (multi)
    initialize_partitions(*multi, rand(), &group, label, grouping_method);
  else
    initialize(nullptr, group.cpu_size[label], rand());
}

void Langevin_State::initialize_partitions(
  MultiGPU& multi, int seed, const Group* group, int label, int grouping_method)
{
  Atom_State<gpurandState>::initialize(multi, label, grouping_method);
  workspace_.resize(multi.number_of_partitions());
  std::vector<int> rank;
  if (group) {
    rank.resize(multi.number_of_atoms());
    for (int i = 0; i < group->cpu_size[label]; ++i)
      rank[group->cpu_contents[group->cpu_size_sum[label] + i]] = i;
  }
  for (auto local : local_atoms(&multi)) {
    const int p = local.index;
    const int n = ids(p).size();
    if (!n)
      continue;
    GPU_Vector<int> sequence;
    if (group) {
      std::vector<int> indices(n);
      for (int i = 0; i < n; ++i)
        indices[i] = rank[ids(p)[i]];
      sequence.resize(n);
      sequence.copy_from_host(indices.data());
      CHECK(gpuStreamSynchronize(nullptr));
    }
    initialize_curand_states<<<(n + 127) / 128, 128, 0, local.stream>>>(
      data(p), n, seed, group ? sequence.data() : local.global_id);
    GPU_CHECK_KERNEL
    if (group)
      CHECK(gpuStreamSynchronize(local.stream));
  }
}

GPU_Vector<double>& Langevin_State::workspace(int p, int size)
{
  auto& buffer = workspace_[p];
  if (buffer.size() < static_cast<size_t>(size))
    buffer.resize(size);
  return buffer;
}

void Langevin_State::apply(MultiGPU* multi, Atom& atom, double c1, double c2)
{
  update(multi);
  for (auto local : local_atoms(multi, atom)) {
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    auto* v = local.atom.velocity_per_atom.data();
    gpu_langevin<<<(n + 127) / 128, 128, 0, local.stream>>>(
      data(local.index), n, c1, c2, local.atom.mass.data(), v, v + n, v + 2 * n);
    GPU_CHECK_KERNEL
  }
  remove_momentum(multi, atom);
}

void Langevin_State::remove_momentum(MultiGPU* multi, Atom& atom)
{
  if (multi)
    workspace_.resize(multi->number_of_partitions());
  for (auto local : local_atoms(multi, atom)) {
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    const int p = local.index;
    auto* v = local.atom.velocity_per_atom.data();
    auto* output = multi ? workspace(p, 4).data() : nullptr;
    gpu_find_momentum<<<4, 1024, 0, local.stream>>>(
      n, local.atom.mass.data(), v, v + n, v + 2 * n, output);
    GPU_CHECK_KERNEL
  }
  Momentum total = {};
  if (multi)
    multi->reduce_sum(workspace_.data(), total.values, 4);
  for (auto local : local_atoms(multi, atom)) {
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    auto* v = local.atom.velocity_per_atom.data();
    gpu_correct_momentum<<<(n + 127) / 128, 128, 0, local.stream>>>(
      n, v, v + n, v + 2 * n, multi != nullptr, total);
    GPU_CHECK_KERNEL
  }
}

void Langevin_State::measure_groups(
  Atom& atom, const Group& group, double* ke, int label, gpuStream_t stream)
{
  const int n = atom.number_of_atoms;
  const auto* v = atom.velocity_per_atom.data();
  const int first = label < 0 ? 0 : label;
  const int count = label < 0 ? group.number : 1;
  find_ke<<<count, 512, 0, stream>>>(
    group.size.data() + first,
    group.size_sum.data() + first,
    group.contents.data(),
    atom.mass.data(),
    v,
    v + n,
    v + 2 * n,
    ke);
  GPU_CHECK_KERNEL
}

void Langevin_State::apply_group(
  Atom& atom, const Group& group, int label, double c1, double c2, int p, gpuStream_t stream)
{
  const int count = group.cpu_size[label];
  if (!count)
    return;
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  gpu_langevin<<<(count + 127) / 128, 128, 0, stream>>>(
    data(p),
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

double Langevin_State::apply_group(MultiGPU& multi, int label, double c1, double c2)
{
  update(multi);
  if (partial_.size() != 2 * workspace_.size())
    partial_.resize(2 * workspace_.size());
  for (auto local : local_atoms(&multi)) {
    const auto& group = local.groups()[0];
    if (!group.cpu_size[label])
      continue;
    const int p = local.index;
    auto& ke = workspace(p, 2);
    measure_groups(local.atom, group, ke.data(), label, local.stream);
    apply_group(local.atom, group, label, c1, c2, p, local.stream);
    measure_groups(local.atom, group, ke.data() + 1, label, local.stream);
    ke.copy_to_host_async(partial_.data() + 2 * p, 2, local.stream);
  }
  double transferred = 0.0;
  for (auto local : local_atoms(&multi)) {
    if (!local.groups()[0].cpu_size[label])
      continue;
    CHECK(gpuStreamSynchronize(local.stream));
    const auto* ke = partial_.data() + 2 * local.index;
    transferred += 0.5 * (ke[0] - ke[1]);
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
    local_states_.initialize(multigpu_, atom.number_of_atoms, rand());
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  if (run_mode_ == RunMode::HEAT_REGION) {
    const int number_of_atoms = atom.number_of_atoms;
    local_states_.initialize(multigpu_, number_of_atoms, rand());
    if (multigpu_)
      return;
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    // Four totals followed by the block partial sums, before and after thermostatting.
    initialize_group_kinetic_energy_workspace(4 + 4 * number_of_blocks);
    return;
  }

  initialize_heat_groups(group);
}

void Ensemble_LAN::initialize_heat_groups(const std::vector<Group>& group)
{
  local_source_.initialize_group(multigpu_, group[0], source);
  local_sink_.initialize_group(multigpu_, group[0], sink);
  if (!multigpu_)
    initialize_group_kinetic_energy_workspace(2 * group[0].number);
}

void Ensemble_LAN::integrate_nvt_lan_half(Atom& atom)
{
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
  local_states_.apply(multigpu_, atom, c1_, c2_);
}

void Ensemble_LAN::integrate_heat_lan_half(const std::vector<Group>& group, Atom& atom)
{
  if (multigpu_) {
    energy_transferred[0] += local_source_.apply_group(*multigpu_, source, c1_, c2_source_);
    energy_transferred[1] += local_sink_.apply_group(*multigpu_, sink, c1_, c2_sink_);
    return;
  }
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
  local_states_.update(multigpu_);
  for (auto local : local_atoms(multigpu_, atom)) {
    const int p = local.index;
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
    auto* states = local_states_.data(p);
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
