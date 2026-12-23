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
  Local_Atom_Range atoms, const Group& group, int label, int grouping_method)
{
  if (auto* multi = atoms.partitions())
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
    std::vector<int> indices;
    if (group) {
      indices.resize(n);
      for (int i = 0; i < n; ++i)
        indices[i] = rank[ids(p)[i]];
      sequence.resize(n);
      sequence.copy_from_host_async(indices.data(), local.stream);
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

void Langevin_State::apply(Atom& atom, double c1, double c2)
{
  update();
  auto atoms = local_atoms(multi_, atom);
  for (auto local : atoms) {
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    auto* v = local.atom.velocity_per_atom.data();
    gpu_langevin<<<(n + 127) / 128, 128, 0, local.stream>>>(
      data(local.index), n, c1, c2, local.atom.mass.data(), v, v + n, v + 2 * n);
    GPU_CHECK_KERNEL
  }
  remove_momentum(atoms);
}

void Langevin_State::remove_momentum(Local_Atom_Range atoms)
{
  auto* multi = atoms.partitions();
  if (multi && workspace_.empty())
    workspace_.resize(multi->number_of_partitions());
  for (auto local : atoms) {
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
  for (auto local : atoms) {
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
  const Atom& atom, const Group& group, double* ke, int label, gpuStream_t stream)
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
    Local_Atoms::group_ids(group, label),
    c1,
    c2,
    atom.mass.data(),
    v,
    v + n,
    v + 2 * n);
  GPU_CHECK_KERNEL
}

void Ensemble::apply_langevin_groups(
  Atom& atom,
  const Group& group,
  int count,
  Langevin_State* states,
  const int* labels,
  const double* c1,
  const double* c2,
  double* transferred,
  const int* active)
{
  if (!multigpu_) {
    const int ng = group.number;
    auto& ke = group_kinetic_energy_;
    auto* values = group_kinetic_energy_cpu_.data();
    Langevin_State::measure_groups(atom, group, ke.data());
    for (int i = 0; i < count; ++i)
      if (!active || active[i])
        states[i].apply_group(atom, group, labels[i], c1[i], c2[i]);
    Langevin_State::measure_groups(atom, group, ke.data() + ng);
    ke.copy_to_host(values, 2 * ng);
    for (int i = 0; i < count; ++i) {
      if (active && !active[i])
        continue;
      transferred[i] += 0.5 * values[labels[i]];
      transferred[i] -= 0.5 * values[ng + labels[i]];
    }
    return;
  }
  for (int i = 0; i < count; ++i)
    if (!active || active[i])
      states[i].update();
  if (local_moments_.empty())
    local_moments_.resize(partition_count());
  for (auto local : atom_range(atom)) {
    if (!local.atom.number_of_atoms)
      continue;
    const int p = local.index;
    const auto& g = local.groups()[0];
    auto& buffer = local_moments_[p];
    if (buffer.size() < size_t(2 * count))
      buffer.resize(2 * count);
    for (int i = 0; i < count; ++i) {
      const int label = labels[i];
      auto* ke = buffer.data() + i * 2;
      if ((active && !active[i]) || !g.cpu_size[label]) {
        CHECK(gpuMemsetAsync(ke, 0, 2 * sizeof(double), local.stream));
        continue;
      }
      Langevin_State::measure_groups(local.atom, g, ke, label, local.stream);
      states[i].apply_group(local.atom, g, label, c1[i], c2[i], p, local.stream);
      Langevin_State::measure_groups(local.atom, g, ke + 1, label, local.stream);
    }
  }
  const auto* values = multigpu_->read_partials(local_moments_.data(), 2 * count);
  for (int i = 0; i < count; ++i) {
    if (active && !active[i])
      continue;
    double delta = 0.0;
    for (int p = 0; p < partition_count(); ++p) {
      const auto* ke = values + 2 * (p * count + i);
      delta += 0.5 * (ke[0] - ke[1]);
    }
    transferred[i] += delta;
  }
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
    local_states_.initialize(atom_range(atom), rand());
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  if (run_mode_ == RunMode::HEAT_REGION) {
    const int number_of_atoms = atom.number_of_atoms;
    local_states_.initialize(atom_range(atom), rand());
    const int number_of_blocks = (number_of_atoms - 1) / 512 + 1;
    // Four totals followed by the block partial sums, before and after thermostatting.
    initialize_group_kinetic_energy_workspace(4 + 4 * number_of_blocks);
    return;
  }

  initialize_heat_groups(atom, group[0]);
}

void Ensemble_LAN::initialize_heat_groups(Atom& atom, const Group& group)
{
  baths_[0].initialize_group(atom_range(atom), group, source);
  baths_[1].initialize_group(atom_range(atom), group, sink);
  initialize_group_kinetic_energy_workspace(2 * group.number);
}

void Ensemble_LAN::integrate_nvt_lan_half(Atom& atom)
{
  c2_ = sqrt((1 - c1_ * c1_) * K_B * temperature);
  local_states_.apply(atom, c1_, c2_);
}

void Ensemble_LAN::integrate_heat_lan_half(const std::vector<Group>& group, Atom& atom)
{
  const int labels[2] = {source, sink};
  const double c1[2] = {c1_, c1_};
  const double c2[2] = {c2_source_, c2_sink_};
  apply_langevin_groups(atom, group[0], 2, baths_, labels, c1, c2, energy_transferred);
}

void Ensemble_LAN::integrate_heat_lan_region_half(const Box& box, Atom& atom)
{
  local_states_.update();
  double single[4] = {};
  for (auto local : atom_range(atom)) {
    const int p = local.index;
    const int n = local.atom.number_of_atoms;
    if (!n)
      continue;
    const int blocks = (n - 1) / 512 + 1;
    const dim3 grid(blocks, 2);
    const auto* x = local.atom.position_per_atom.data();
    auto* v = local.atom.velocity_per_atom.data();
    const auto* mass = local.atom.mass.data();
    auto& ke = multigpu_ ? local_states_.workspace(p, 4 + 4 * blocks) : group_kinetic_energy_;
    auto* states = local_states_.data(p);
    find_ke_region<<<grid, 512, 0, local.stream>>>(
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

    gpu_langevin_region<<<(n - 1) / 128 + 1, 128, 0, local.stream>>>(
      states,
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

    find_ke_region<<<grid, 512, 0, local.stream>>>(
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

    sum_ke_region<<<4, 512, 0, local.stream>>>(blocks, ke.data() + 4, ke.data());
    GPU_CHECK_KERNEL

    if (!multigpu_)
      ke.copy_to_host(single, 4);
  }
  const auto* values = multigpu_ ? multigpu_->read_partials(local_states_.workspaces(), 4) : single;
  for (int p = 0; p < partition_count(); ++p) {
    const auto* ek2 = values + 4 * p;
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

    if (sample_thermo)
      find_thermo(box.get_volume(), group, atom, thermo);
  } else if (use_region_) {
    integrate_heat_lan_region_half(box, atom);
  } else {
    integrate_heat_lan_half(group, atom);
  }
}
