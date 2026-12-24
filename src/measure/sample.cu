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

#include "force/force.cuh"
#include "force/neighbor.cuh"
#include "measure/transport/reduction.cuh"
#include "model/box.cuh"
#include "multigpu/local_atoms.cuh"
#include "sample.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <limits>
#include <string>

void Structure_Cells::checked_grid(
  Box& box, double cutoff, int num_atoms, int num_bins[3], const char* name)
{
  constexpr long long MIN_CELL_LIMIT = 1LL << 24;
  constexpr long long CELLS_PER_ATOM_LIMIT = 64;
  if (box.is_small_box(cutoff)) {
    PRINT_INPUT_ERROR((std::string() + "The box has a thickness <= 2 " + name +
                       " radial cutoffs in a periodic direction.\n"
                       "Please increase the box size or reduce the " +
                       name + " cutoff.")
                        .c_str());
  }

  const double cell_width = 0.5 * cutoff;
  if (!std::isfinite(1.0 / cell_width)) {
    PRINT_INPUT_ERROR(
      (std::string() + "The " + name + " search cutoff is too small for cell binning.").c_str());
  }

  constexpr int max_bins = std::numeric_limits<int>::max();
  const long long atom_limit = CELLS_PER_ATOM_LIMIT * (num_atoms > 0 ? num_atoms : 1);
  const long long cell_limit = atom_limit > MIN_CELL_LIMIT ? atom_limit : MIN_CELL_LIMIT;
  const int max_cells = cell_limit < max_bins ? static_cast<int>(cell_limit) : max_bins;
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  int num_cells = 1;
  for (int d = 0; d < 3; ++d) {
    if (!periodic[d]) {
      continue;
    }
    const double bins = std::floor((volume / box.get_area(d)) / cell_width);
    if (!(bins >= 1.0 && bins <= max_bins - 2) || static_cast<int>(bins) > max_cells / num_cells) {
      PRINT_INPUT_ERROR((std::string() + "The " + name +
                         " cell grid exceeds the supported number of bins.\n"
                         "Please increase the " +
                         name + " search cutoff.")
                          .c_str());
    }
    num_cells *= static_cast<int>(bins);
  }

  box.get_num_bins(cell_width, num_bins);
  if (!box.pbc_x) {
    box.thickness_x = 0.0;
  }
  if (!box.pbc_y) {
    box.thickness_y = 0.0;
  }
  if (!box.pbc_z) {
    box.thickness_z = 0.0;
  }
}

void Structure_Cells::build(
  int n,
  double width,
  const int* bins,
  Box& box,
  const GPU_Vector<double>& position,
  gpuStream_t stream)
{
  if (
    !stream && source == position.data() && n == atoms && cell_width == width &&
    std::equal(bins, bins + 3, shape))
    return;
  find_cell_list(n, width, bins, box, position, scan, counts, offsets, contents, nullptr, stream);
  source = stream ? nullptr : position.data();
  atoms = n;
  cell_width = width;
  std::copy_n(bins, 3, shape);
}

void Structure_Cells::neighbors(
  int n,
  double cutoff,
  Box& box,
  const GPU_Vector<double>& position,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  source = nullptr;
  if (!status.size())
    status.resize(1);
  find_neighbor(
    n,
    cutoff,
    box,
    position,
    scan,
    counts,
    offsets,
    contents,
    NN,
    NL,
    status.data(),
    false,
    nullptr,
    false);
}

void Measure_Sample::prepare_cells(int n)
{
  if (!cells_) {
    cells_ = std::make_unique<Structure_Cells>();
    cells_->counts.resize(n);
    cells_->offsets.resize(n);
    cells_->contents.resize(n);
  }
}

void Measure_Sample::bind(MultiGPU* gpu)
{
  gpu_ = gpu;
  if (gpu)
    for (auto* field :
         {&position,
          &velocity,
          &spin,
          &spin_velocity,
          &force,
          &mforce,
          &potential,
          &unwrapped,
          &atom_virial,
          &mass})
      field->bind(this);
}

void Measure_Sample::begin()
{
  fields_ready_ = true;
  virial_ready_ = 0;
  force.begin();
  atom_virial.begin();
  mass.begin();
  charge_ready_ = false;
  bec_ready_ = false;
  position.begin();
  velocity.begin();
  spin.begin();
  mforce.begin();
  spin_velocity.begin();
  potential.begin();
  unwrapped.begin();
  structure_ready_ = false;
  local_structure_ = false;
  if (cells_)
    cells_->source = nullptr;
  for (auto& field : fields_)
    field.valid = false;
  if (gpu_ && structure_cutoff > 0 && parts_.empty())
    parts_ = std::vector<Structure_Partition>(gpu_->number_of_partitions());
  for (auto& part : parts_) {
    part.ready = false;
    part.cells.source = nullptr;
  }
}

void Measure_Sample::invalidate_charge()
{
  for (auto& field : fields_)
    if (field.scalar == &Atom::model_charge || field.scalar == &Atom::model_bec)
      field.valid = false;
  charge_ready_ = false;
  bec_ready_ = false;
}

void Measure_Sample::invalidate_forces()
{
  fields_ready_ = false;
  virial_ready_ = 0;
  force.begin();
  atom_virial.begin();
  for (auto& field : fields_)
    if (field.number == &Atom::force_per_atom || field.number == &Atom::virial_per_atom)
      field.valid = false;
}

void Measure_Sample::wait_for_fields()
{
  if (gpu_ && !fields_ready_) {
    gpu_->synchronize();
    fields_ready_ = true;
  }
}

void Measure_Sample::copy_types(Atom& atom, std::vector<int>& values)
{
  if (gpu_) {
    wait_for_fields();
    gpu_->gather<int>(&Atom::type, values, nullptr, nullptr, true);
  } else {
    atom.type.copy_to_host(values.data());
  }
}

void Measure_Sample::copy_local(int p, GPU_Vector<double>& source, std::vector<double>& values)
{
  if (!gpu_) {
    source.copy_to_host(values.data());
    return;
  }
  const auto& ids = gpu_->partition(p).cpu_global_id;
  host_double_.resize(ids.size());
  source.copy_to_host(host_double_.data(), ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    values[ids[i]] = host_double_[i];
}

GPU_Vector<float>& Measure_Sample::charge_source(Atom& atom, Force& force) const
{
  auto& model = force.get_potential(0).get_charge_reference();
  return static_cast<int>(model.size()) == atom.number_of_atoms ? model : atom.charge;
}

GPU_Vector<float>& Measure_Sample::bec_source(Force& force) const
{
  return force.get_potential(0).get_bec_reference();
}

const std::vector<float>& Measure_Sample::charge(
  Atom& atom, Force& force, bool enabled, bool predicted, int method, int group)
{
  if (enabled && gpu_)
    return get(predicted ? &Atom::model_charge : &Atom::charge, method, group);
  if (enabled && !charge_ready_) {
    charge_source(atom, force).copy_to_host(atom.cpu_charge.data());
    charge_ready_ = true;
  }
  return atom.cpu_charge;
}

const std::vector<float>& Measure_Sample::bec(Force& force, bool enabled, int method, int group)
{
  if (enabled && gpu_)
    return get(&Atom::model_bec, method, group);
  if (enabled && !bec_ready_) {
    auto& field = bec_source(force);
    bec_.resize(field.size());
    field.copy_to_host(bec_.data());
    bec_ready_ = true;
  }
  return bec_;
}

void Measure_Sample::prepare_virial(int components)
{
  auto* gpu = gpu_;
  if (total_.size() >= size_t(components))
    return;
  total_.resize(components);
  partial_.resize(gpu ? gpu->number_of_partitions() : 1);
  for (size_t p = 0; p < partial_.size(); ++p) {
    gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
    partial_[p].resize(components);
  }
}

const std::vector<double>& Measure_Sample::virial(GPU_Vector<double>& data, size_t components)
{
  auto* gpu = gpu_;
  if (gpu)
    components = total_.size();
  if (virial_ready_ >= components)
    return total_;
  wait_for_fields();
  const size_t count = components - virial_ready_;
  for (size_t p = 0; p < partial_.size(); ++p) {
    auto& local = gpu ? gpu->local_atom(p).virial_per_atom : data;
    const int n = gpu ? gpu->local_atom(p).number_of_atoms : local.size() / 9;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
    const auto stream = gpu ? gpu->stream(p) : nullptr;
    sum_components(n, count, local.data() + virial_ready_ * n, partial_[p].data(), 1, stream);
  }
  if (gpu)
    gpu->reduce_sum(partial_.data(), total_.data(), total_.size());
  else
    partial_[0].copy_to_host(total_.data() + virial_ready_, count);
  virial_ready_ = components;
  return total_;
}

Measure_Sample::Field& Measure_Sample::find(Number number, Scalar scalar, int method, int group)
{
  if (method < 0)
    group = -1;
  for (auto& field : fields_)
    if (
      field.number == number && field.scalar == scalar && field.method == method &&
      field.group == group)
      return field;
  fields_.emplace_back();
  auto& field = fields_.back();
  field.number = number;
  field.scalar = scalar;
  field.method = method;
  field.group = group;
  return field;
}

template <typename T>
static __global__ void
pack_group(int count, int n, int width, const int* ids, const T* data, T* packed)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < count)
    for (int d = 0; d < width; ++d)
      packed[i + size_t(d) * count] = data[ids[i] + size_t(d) * n];
}

template <typename T>
static void read_group(
  MultiGPU& gpu,
  GPU_Vector<T> Atom::* field,
  int method,
  int group,
  const std::vector<T>* full,
  std::vector<T>& values,
  std::vector<GPU_Vector<T>>& packed,
  std::vector<T>& host,
  int& previous,
  std::vector<int>& index)
{
  const auto& global = gpu.groups()[method];
  const int total = global.cpu_size[group];
  if (!total) {
    values.clear();
    return;
  }
  if (full) {
    const size_t n = gpu.number_of_atoms();
    const size_t width = full->size() / n;
    values.resize(width * total);
    for (int i = 0; i < total; ++i) {
      const int id = global.cpu_contents[global.cpu_size_sum[group] + i];
      for (size_t d = 0; d < width; ++d)
        values[i + d * total] = (*full)[id + d * n];
    }
    return;
  }
  if (previous != method) {
    index.resize(gpu.number_of_atoms());
    for (int g = 0; g < global.number; ++g)
      for (int i = 0; i < global.cpu_size[g]; ++i)
        index[global.cpu_contents[global.cpu_size_sum[g] + i]] = i;
    previous = method;
  }
  if (packed.empty())
    packed.resize(gpu.number_of_partitions());
  size_t width = 0;
  int written = 0;
  for (auto local : local_atoms(&gpu)) {
    const auto& g = local.groups()[method];
    const int count = g.cpu_size[group];
    if (!count)
      continue;
    const size_t n = local.atom.number_of_atoms;
    auto& source = local.atom.*field;
    if (!width)
      width = source.size() / n;
    if (!width || source.size() != width * n)
      PRINT_INPUT_ERROR("Invalid group field size.");
    auto& buffer = packed[local.index];
    if (buffer.size() != width * count)
      buffer.resize_reuse(width * count);
    pack_group<<<(count - 1) / 128 + 1, 128, 0, local.stream>>>(
      count, n, width, g.ids(group), source.data(), buffer.data());
    GPU_CHECK_KERNEL
    gpu.partition(local.index).begin_readback(buffer);
    written += count;
  }
  if (written != total)
    PRINT_INPUT_ERROR("Inconsistent group size across partitions.");
  values.resize(width * total);
  for (auto local : local_atoms(&gpu)) {
    const auto& g = local.groups()[method];
    const int count = g.cpu_size[group];
    if (!count)
      continue;
    auto& part = gpu.partition(local.index);
    const auto* data = part.finish_readback(packed[local.index], host);
    const auto& ids = part.cpu_global_id;
    for (int i = 0; i < count; ++i) {
      const int id = ids[g.cpu_contents[g.cpu_size_sum[group] + i]];
      const int row = index[id];
      if (row >= total || global.cpu_label[id] != group)
        PRINT_INPUT_ERROR("Invalid group atom index.");
      for (size_t d = 0; d < width; ++d)
        values[row + d * total] = data[i + d * count];
    }
  }
}

const std::vector<double>& Measure_Sample::get(Number key, int method, int group)
{
  wait_for_fields();
  auto& gpu = *gpu_;
  auto& full = find(key, nullptr, -1, -1);
  auto& values = key == &Atom::position_per_atom ? structure_.position : full.values;
  if (method < 0) {
    if (!full.valid)
      gpu.gather<double>(key, values, nullptr, &host_double_, true);
    full.valid = true;
    return values;
  }
  auto& selected = find(key, nullptr, method, group);
  if (!selected.valid)
    read_group(
      gpu,
      key,
      method,
      group,
      full.valid ? &values : nullptr,
      selected.values,
      packed_double_,
      host_double_,
      method_,
      group_index_);
  selected.valid = true;
  return selected.values;
}

const std::vector<float>& Measure_Sample::get(Scalar key, int method, int group)
{
  wait_for_fields();
  auto& gpu = *gpu_;
  auto& full = find(nullptr, key, -1, -1);
  if (method < 0) {
    if (!full.valid)
      gpu.gather<float>(key, full.floats, nullptr, &host_float_, true);
    full.valid = true;
    return full.floats;
  }
  auto& selected = find(nullptr, key, method, group);
  if (!selected.valid)
    read_group(
      gpu,
      key,
      method,
      group,
      full.valid ? &full.floats : nullptr,
      selected.floats,
      packed_float_,
      host_float_,
      method_,
      group_index_);
  selected.valid = true;
  return selected.floats;
}

Structure_Data Measure_Sample::structure_data(const Atom& atom, const Box& box, int p, bool bead)
{
  if (!gpu_)
    return {
      atom.type,
      bead ? atom.position_beads[0] : atom.position_per_atom,
      cells(),
      atom.number_of_atoms,
      nullptr,
      nullptr};
  if (!structure_ready_) {
    get(&Atom::position_per_atom);
    structure_.prepare(*gpu_, box, structure_cutoff);
    structure_ready_ = true;
  }
  auto& part = parts_[p];
  if (!part.ready)
    part.prepare(structure_, atom, p);
  return {part.type, part.position, part.cells, int(part.owned.size()), part.centers.data(), &part};
}

Structure_Data Measure_Sample::histogram_data(const Atom& atom, const Box& box, int p, bool bead)
{
  if (!gpu_ || structure_ready_ || bead)
    return structure_data(atom, box, p, bead);
  if (!local_structure_) {
    if (!gpu_->can_reuse_neighbors(box, structure_cutoff, structure_cutoff))
      return structure_data(atom, box, p);
    local_structure_ = true;
  }
  auto& local = gpu_->partition(p);
  auto& part = parts_[p];
  return {
    local.local_type,
    local.local_position,
    part.cells,
    local.atom.number_of_atoms,
    nullptr,
    &part,
    &local.group};
}

const std::vector<double>& Sample_Field::get(Atom& atom, bool enabled, int method, int group)
{
  if (enabled && sample_)
    return sample_->get(source_, method, group);
  auto& host = host_ ? atom.*host_ : data_;
  if (enabled && !valid_) {
    auto& field = source(atom);
    host.resize(field.size());
    field.copy_to_host(host.data());
    valid_ = true;
  }
  return host;
}

const std::vector<double>& Sample_Field::read(Atom& atom, std::vector<double>& scratch)
{
  if (sample_ || valid_)
    return get(atom);
  auto& field = source(atom);
  if (scratch.size() < field.size())
    scratch.resize(field.size());
  field.copy_to_host(scratch.data());
  return scratch;
}
