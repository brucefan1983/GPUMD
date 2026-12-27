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
#include "model/local_atoms.cuh"
#include "sample.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <limits>
#include <string>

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
  for (auto* field : fields())
    field->bind(gpu ? this : nullptr);
}

void Measure_Sample::begin()
{
  virial_ready_ = 0;
  charge_ready_ = false;
  bec_ready_ = false;
  for (auto* field : fields())
    field->begin();
  if (cells_) {
    cells_->source = nullptr;
    cells_->candidates = {};
  }
}

void Measure_Sample::invalidate_forces()
{
  virial_ready_ = 0;
  force.begin();
  atom_virial.begin();
}

void Measure_Sample::gather(GPU_Vector<double> Atom::* source, std::vector<double>& values)
{
  gpu_->gather<double>(source, values, nullptr, &scratch_double_, true);
}

void Measure_Sample::copy_types(Atom& atom, std::vector<int>& values)
{
  if (gpu_) {
    gpu_->gather<int>(&Atom::type, values, nullptr, nullptr, true);
  } else {
    atom.type.copy_to_host(values.data());
  }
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

const std::vector<float>&
Measure_Sample::charge(Atom& atom, Force& force, bool enabled, bool predicted)
{
  if (enabled && (!charge_ready_ || predicted_charge_ != predicted)) {
    if (gpu_) {
      const auto source = predicted ? &Atom::model_charge : &Atom::charge;
      gpu_->gather<float>(source, charge_, nullptr, &scratch_float_, true);
    } else {
      charge_source(atom, force).copy_to_host(atom.cpu_charge.data());
    }
    predicted_charge_ = predicted;
    charge_ready_ = true;
  }
  return gpu_ ? charge_ : atom.cpu_charge;
}

const std::vector<float>& Measure_Sample::bec(Force& force, bool enabled)
{
  if (enabled && !bec_ready_) {
    if (gpu_) {
      gpu_->gather<float>(&Atom::model_bec, bec_, nullptr, &scratch_float_, true);
    } else {
      auto& field = bec_source(force);
      bec_.resize(field.size());
      field.copy_to_host(bec_.data());
    }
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
  const size_t count = components - virial_ready_;
  for (size_t p = 0; p < partial_.size(); ++p) {
    auto& local_atoms = gpu ? gpu->local_atom(p).virial_per_atom : data;
    const int n = gpu ? gpu->local_atom(p).number_of_atoms : local_atoms.size() / 9;
    if (!n)
      continue;
    gpu_detail::Device_Guard guard(gpu ? gpu->device_id(p) : 0, gpu != nullptr);
    const auto stream = gpu ? gpu->stream(p) : nullptr;
    sum_components(n, count, local_atoms.data() + virial_ready_ * n, partial_[p].data(), 1, stream);
  }
  if (gpu)
    gpu->reduce_sum(partial_.data(), total_.data(), total_.size());
  else
    partial_[0].copy_to_host(total_.data() + virial_ready_, count);
  virial_ready_ = components;
  return total_;
}

Structure_Data Measure_Sample::structure_data(
  const Atom& atom, const Box&, int p, Structure_Data::Layout, bool bead)
{
  if (gpu_)
    return partition_data(p);
  return {
    atom.type,
    bead ? atom.position_beads[0] : atom.position_per_atom,
    *cells_,
    atom.number_of_atoms,
    nullptr};
}

const std::vector<double>& Sample_Field::get(Atom& atom, bool enabled)
{
  auto& host = host_ && !sample_ ? atom.*host_ : data_;
  if (enabled && !valid_) {
    if (sample_) {
      sample_->gather(source_, host);
    } else {
      auto& field = source(atom);
      host.resize(field.size());
      field.copy_to_host(host.data());
    }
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

template <typename T>
static __global__ void gather_dumped_atoms(
  const int number_to_dump,
  const int number_of_atoms,
  const int components,
  const int* indices,
  const T* source,
  T* destination)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_to_dump) {
    const int m = indices[n];
    for (int d = 0; d < components; ++d) {
      destination[n + number_to_dump * d] = source[m + number_of_atoms * d];
    }
  }
}

template <typename T>
static const std::vector<T>& read_sample(
  const GPU_Vector<T>* source,
  const std::vector<T>* cached,
  int n,
  int components,
  const Group* group,
  int label,
  GPU_Vector<T>& gathered,
  std::vector<T>& host)
{
  if (cached && cached->size() != size_t(n) * components)
    PRINT_INPUT_ERROR("Invalid NetCDF field size.");
  if (!group && cached)
    return *cached;
  const int count = group ? group->cpu_size[label] : n;
  const size_t size = size_t(count) * components;
  if (host.size() < size)
    host.resize(size);
  if (!group) {
    source->copy_to_host(host.data(), size);
  } else if (cached) {
    const int* ids = group->cpu_contents.data() + group->cpu_size_sum[label];
    for (int d = 0; d < components; ++d)
      for (int i = 0; i < count; ++i)
        host[i + d * count] = (*cached)[ids[i] + d * n];
  } else {
    if (gathered.size() < size)
      gathered.resize(size);
    gather_dumped_atoms<<<(count - 1) / 128 + 1, 128>>>(
      count, n, components, group->ids(label), source->data(), gathered.data());
    GPU_CHECK_KERNEL
    gathered.copy_to_host(host.data(), size);
  }
  return host;
}

const std::vector<double>&
Measure_Sample::read(Atom& atom, Sample_Field& field, int components, const Group* group, int label)
{
  return read_sample(
    &field.source(atom),
    field.cached(atom),
    atom.number_of_atoms,
    components,
    group,
    label,
    gathered_double_,
    scratch_double_);
}

const std::vector<float>&
Measure_Sample::read_charge(Atom& atom, Force& force, const Group* group, int label)
{
  const auto* cached = charge_ready_ ? &atom.cpu_charge : nullptr;
  if (gpu_)
    cached = &charge(atom, force, true, predicted_charge_);
  return read_sample(
    cached ? nullptr : &charge_source(atom, force),
    cached,
    atom.number_of_atoms,
    1,
    group,
    label,
    gathered_float_,
    scratch_float_);
}

const std::vector<float>&
Measure_Sample::read_bec(Atom& atom, Force& force, const Group* group, int label)
{
  if (gpu_)
    bec(force, true);
  return read_sample(
    bec_ready_ ? nullptr : &bec_source(force),
    bec_ready_ ? &bec_ : nullptr,
    atom.number_of_atoms,
    9,
    group,
    label,
    gathered_float_,
    scratch_float_);
}

Structure_Data Measure_Sample::partition_data(int p)
{
  if (structure_cutoff > gpu_->cutoff())
    PRINT_INPUT_ERROR("Structure cutoff exceeds the partition neighbor radius.");
  if (parts_.empty())
    parts_ = std::vector<Structure_Data::Partition>(gpu_->number_of_partitions());
  auto& part = parts_[p];
  auto& local = gpu_->partition(p);
  part.local = &local;
  part.cells.candidates = candidate_list(local.neighbor_manager, local.num_centers);
  part.cells.global_id = local.local_id.data();
  return {
    local.local_type, local.local_position, part.cells, local.atom.number_of_atoms, nullptr, &part};
}

GPU_Vector<double>& Structure_Data::Partition::clear_histogram(size_t n)
{
  if (histogram.size() != n)
    histogram.resize_reuse(n);
  histogram.fill(0.0);
  return histogram;
}

void Structure_Data::Partition::collect_rows(
  const GPU_Vector<double>& buffer, std::vector<double>& values, size_t columns)
{
  const auto& ids = local->cpu_global_id;
  host.resize(ids.size() * columns);
  buffer.copy_to_host(host.data(), host.size());
  for (size_t i = 0; i < ids.size(); ++i)
    std::copy_n(host.data() + i * columns, columns, values.data() + size_t(ids[i]) * columns);
}
