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
Reference:
G. Bussi and M. Parrinello, Phys. Rev. E 75, 056707 (2007).

Major contributors:
  Zheyong Fan: Initial implementation.
  Jia Sun: Faster region-based Langevin heat baths.
------------------------------------------------------------------------------*/

#include "ensemble_lan.cuh"
#include "integrate/langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>

void Langevin_State::initialize(Local_Atom_Range atoms, int seed)
{
  Atom_State<gpurandState>::initialize(atoms);
  workspace_.resize(atoms.size());
  for (auto local_atoms : atoms) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    initialize_curand_states<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      data(local_atoms.index), n, seed, local_atoms.global_id);
    GPU_CHECK_KERNEL
  }
}

void Langevin_State::initialize_group(
  Local_Atom_Range atoms, const Group& group, int label, int grouping_method)
{
  const int seed = rand();
  Atom_State<gpurandState>::initialize(atoms);
  std::vector<int> rank;
  if (atoms.size() > 1) {
    rank.resize(atoms.number_of_atoms());
    for (int i = 0; i < group.cpu_size[label]; ++i)
      rank[group.cpu_contents[group.cpu_size_sum[label] + i]] = i;
  }
  for (auto local_atoms : atoms) {
    const int p = local_atoms.index;
    const auto& local_group = local_atoms.group(group, grouping_method);
    const int n = local_group.cpu_size[label];
    if (!n)
      continue;
    GPU_Vector<int> sequence;
    std::vector<int> indices;
    if (!rank.empty()) {
      indices.resize(n);
      const int start = local_group.cpu_size_sum[label];
      for (int i = 0; i < n; ++i)
        indices[i] = rank[global_id(p, local_group.cpu_contents[start + i])];
      sequence.resize(n);
      sequence.copy_from_host_async(indices.data(), local_atoms.stream);
    }
    initialize_curand_states<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      data(p), n, seed, sequence.data(), local_group.ids(label));
    GPU_CHECK_KERNEL
    if (!rank.empty())
      CHECK(gpuStreamSynchronize(local_atoms.stream));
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
  auto atoms = get_local_atoms(atom);
  for (auto local_atoms : atoms) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    auto* v = local_atoms.atom.velocity_per_atom.data();
    gpu_langevin<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      data(local_atoms.index), n, c1, c2, local_atoms.atom.mass.data(), v, v + n, v + 2 * n);
    GPU_CHECK_KERNEL
  }
  remove_momentum(atoms);
}

void Langevin_State::remove_momentum(Local_Atom_Range atoms)
{
  const bool combine = atoms.size() > 1;
  if (combine && workspace_.empty())
    workspace_.resize(atoms.size());
  for (auto local_atoms : atoms) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    const int p = local_atoms.index;
    auto* v = local_atoms.atom.velocity_per_atom.data();
    auto* output = combine ? workspace(p, 4).data() : nullptr;
    gpu_find_momentum<<<4, 1024, 0, local_atoms.stream>>>(
      n, local_atoms.atom.mass.data(), v, v + n, v + 2 * n, output);
    GPU_CHECK_KERNEL
  }
  Momentum total = {};
  if (combine)
    atoms.reduce_sum(workspace_.data(), total.values, 4);
  for (auto local_atoms : atoms) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    auto* v = local_atoms.atom.velocity_per_atom.data();
    gpu_correct_momentum<<<(n + 127) / 128, 128, 0, local_atoms.stream>>>(
      n, v, v + n, v + 2 * n, combine, total);
    GPU_CHECK_KERNEL
  }
}

static void measure_groups(
  const Local_Atoms& local_atoms, const Group& group, double* ke, int count, const int* labels)
{
  const auto& atom = local_atoms.atom;
  const int n = atom.number_of_atoms;
  const auto* v = atom.velocity_per_atom.data();
  find_ke<<<count, 512, 0, local_atoms.stream>>>(
    group.size.data(),
    group.size_sum.data(),
    group.contents.data(),
    atom.mass.data(),
    v,
    v + n,
    v + 2 * n,
    ke,
    labels);
  GPU_CHECK_KERNEL
}

void Langevin_State::apply_group(
  const Local_Atoms& local_atoms,
  const Group& group,
  int label,
  double c1,
  double c2,
  Fixed_Components fixed)
{
  const int count = group.cpu_size[label];
  if (!count)
    return;
  auto& atom = local_atoms.atom;
  const int n = atom.number_of_atoms;
  auto* v = atom.velocity_per_atom.data();
  auto* states = data(local_atoms.index);
  gpu_langevin<<<(count + 127) / 128, 128, 0, local_atoms.stream>>>(
    states, count, c1, c2, atom.mass.data(), v, v + n, v + 2 * n, group.ids(label), fixed);
  GPU_CHECK_KERNEL
}

static constexpr int heat_record_size = 4;
static constexpr int heat_batch_size = 128 * 2 * heat_record_size;

void Ensemble::prepare_langevin_energy(Atom& atom, int size, const std::vector<int>& labels)
{
  auto atoms = get_local_atoms(atom);
  langevin_energy_.resize(atoms.size());
  Local_Atom_Range::resize_partials(langevin_energy_, size);
  langevin_totals_.resize(size);
  if (labels.empty())
    return;
  langevin_labels_.resize(atoms.size());
  for (auto local : atoms) {
    auto& ids = langevin_labels_[local.index];
    ids.resize(labels.size());
    ids.copy_from_host_async(labels.data(), local.stream);
  }
}

void Ensemble::request_energy_transfer(Atom& atom)
{
  if (type == EnsembleType::HEAT_LAN)
    prepare_langevin_energy(atom, heat_batch_size, bath_labels_);
}

double* Ensemble::langevin_record(const Local_Atoms& local)
{
  if (langevin_energy_.empty())
    return nullptr;
  double* record = langevin_energy_[local.index].data() + langevin_offset_;
  if (!local.atom.number_of_atoms && type == EnsembleType::HEAT_LAN)
    CHECK(gpuMemsetAsync(record, 0, heat_record_size * sizeof(double), local.stream));
  return record;
}

void Ensemble::apply_langevin_groups(
  Atom& atom,
  const std::vector<Group>& group,
  int count,
  Langevin_State& states,
  const int* labels,
  const double* c1,
  const double* c2,
  double* transferred,
  const int* active)
{
  auto atoms = get_local_atoms(atom);
  for (auto local_atoms : atoms) {
    auto* ke = langevin_record(local_atoms);
    if (!local_atoms.atom.number_of_atoms)
      continue;
    const int p = local_atoms.index;
    const auto& groups = local_atoms.groups(group);
    const auto& g = groups[0];
    const auto fixed = fixed_components(groups);
    const int* ids = ke ? langevin_labels_[p].data() : nullptr;
    if (ke)
      measure_groups(local_atoms, g, ke, count, ids);
    for (int i = 0; i < count; ++i)
      if (!active || active[i])
        states.apply_group(local_atoms, g, labels[i], c1[i], c2[i], fixed);
    if (ke)
      measure_groups(local_atoms, g, ke + count, count, ids);
  }
  if (type == EnsembleType::HEAT_LAN)
    return;
  const auto* values =
    atoms.read_partials(langevin_energy_.data(), langevin_totals_.data(), 2 * count);
  for (int i = 0; i < count; ++i) {
    if (active && !active[i])
      continue;
    int j = i;
    for (int p = 0; p < atoms.size(); ++p, j += 2 * count)
      transferred[i] += 0.5 * (values[j] - values[j + count]);
  }
}

Ensemble_LAN::Ensemble_LAN() = default;

Ensemble_LAN::Ensemble_LAN(const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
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

    parse_temperature(tokens, temperature1_, temperature2_);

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
  run_mode_ = num_param == 17 ? RunMode::HEAT_REGION : RunMode::HEAT_GROUP;

  parse_heat_temperature(tokens);

  if (run_mode_ == RunMode::HEAT_REGION) {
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
  if (run_mode_ == RunMode::HEAT_REGION) {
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
    local_states_.initialize(get_local_atoms(atom), rand());
    return;
  }

  c2_source_ = sqrt((1 - c1_ * c1_) * K_B * (temperature + delta_temperature));
  c2_sink_ = sqrt((1 - c1_ * c1_) * K_B * (temperature - delta_temperature));

  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  if (run_mode_ == RunMode::HEAT_REGION) {
    local_states_.initialize(get_local_atoms(atom), rand());
    return;
  }

  initialize_heat_groups(atom, group);
}

void Ensemble_LAN::initialize_heat_groups(Atom& atom, const std::vector<Group>& group)
{
  bath_dof(group, source, false);
  bath_dof(group, sink, false);
  bath_labels_ = {source, sink};
  local_states_.initialize_group(get_local_atoms(atom), group[0], source);
  local_states_.initialize_group(get_local_atoms(atom), group[0], sink);
  if (type == EnsembleType::HEAT_TTM)
    prepare_langevin_energy(atom, heat_record_size, bath_labels_);
}

void Ensemble_LAN::integrate_nvt_lan_half(Atom& atom)
{
  const double c2 = sqrt((1 - c1_ * c1_) * K_B * temperature);
  local_states_.apply(atom, c1_, c2);
}

void Ensemble_LAN::integrate_heat_lan_half(const std::vector<Group>& group, Atom& atom)
{
  const double c1[2] = {c1_, c1_};
  const double c2[2] = {c2_source_, c2_sink_};
  apply_langevin_groups(
    atom, group, 2, local_states_, bath_labels_.data(), c1, c2, energy_transferred);
}

static void measure_regions(
  const Local_Atoms& local,
  const Box& box,
  const Langevin_Region& source,
  const Langevin_Region& sink,
  int blocks,
  double* ke)
{
  const auto& atom = local.atom;
  const int n = atom.number_of_atoms;
  const auto* x = atom.position_per_atom.data();
  const auto* v = atom.velocity_per_atom.data();
  const dim3 grid(blocks, 2);
  find_ke_region<<<grid, 512, 0, local.stream>>>(
    n, box, source, sink, x, x + n, x + 2 * n, atom.mass.data(), v, v + n, v + 2 * n, ke);
  GPU_CHECK_KERNEL
}

void Ensemble_LAN::integrate_heat_lan_region_half(
  const std::vector<Group>& group, const Box& box, Atom& atom)
{
  for (auto local_atoms : get_local_atoms(atom)) {
    auto* record = langevin_record(local_atoms);
    const int p = local_atoms.index;
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    const int blocks = (n - 1) / 512 + 1;
    const auto* x = local_atoms.atom.position_per_atom.data();
    auto* v = local_atoms.atom.velocity_per_atom.data();
    const auto* mass = local_atoms.atom.mass.data();
    auto* states = local_states_.data(p);
    double* ke = record ? local_states_.workspace(p, heat_record_size * blocks).data() : nullptr;
    if (record)
      measure_regions(local_atoms, box, source_region_, sink_region_, blocks, ke);

    gpu_langevin_region<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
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
      v + 2 * n,
      fixed_components(local_atoms.groups(group)));
    GPU_CHECK_KERNEL

    if (record) {
      measure_regions(local_atoms, box, source_region_, sink_region_, blocks, ke + 2 * blocks);
      sum_ke_region<<<heat_record_size, 512, 0, local_atoms.stream>>>(blocks, ke, record);
      GPU_CHECK_KERNEL
    }
  }
}

const double* Ensemble_LAN::read_energy_transferred(Atom& atom)
{
  if (!langevin_offset_)
    return energy_transferred;
  const auto atoms = get_local_atoms(atom);
  const int width = langevin_offset_;
  const auto* values =
    atoms.read_partials(langevin_energy_.data(), langevin_totals_.data(), width, true);
  for (int i = 0; i < width; i += heat_record_size) {
    for (int p = 0; p < atoms.size(); ++p) {
      const auto* ke = values + p * width + i;
      for (int j = 0; j < 2; ++j) {
        if (run_mode_ == RunMode::HEAT_GROUP) {
          energy_transferred[j] += 0.5 * (ke[j] - ke[j + 2]);
        } else {
          energy_transferred[j] += ke[j] * 0.5;
          energy_transferred[j] -= ke[j + 2] * 0.5;
        }
      }
    }
  }
  langevin_offset_ = 0;
  return energy_transferred;
}

void Ensemble_LAN::apply_half(const std::vector<Group>& group, const Box& box, Atom& atom)
{
  if (type == EnsembleType::NVT_LAN) {
    integrate_nvt_lan_half(atom);
    return;
  }
  if (run_mode_ == RunMode::HEAT_REGION)
    integrate_heat_lan_region_half(group, box, atom);
  else
    integrate_heat_lan_half(group, atom);
  if (!langevin_energy_.empty()) {
    langevin_offset_ += heat_record_size;
    if (langevin_offset_ == heat_batch_size)
      read_energy_transferred(atom);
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
  apply_half(group, box, atom);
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
  apply_half(group, box, atom);
  if (run_mode_ == RunMode::NONE && full_thermo)
    find_thermo(box.get_volume(), group, atom, thermo);
}
