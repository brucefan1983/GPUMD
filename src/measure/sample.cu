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
  if (!search_.cells) {
    search_.cells = std::make_unique<Structure_Cells>();
    search_.cells->counts.resize(n);
    search_.cells->offsets.resize(n);
    search_.cells->contents.resize(n);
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
  if (structure_cutoff > 0 || search_.cells)
    search_.begin();
  for (auto& field : double_fields_)
    field.valid = false;
  for (auto& field : float_fields_)
    field.valid = false;
}

void Measure_Sample::invalidate_forces()
{
  virial_ready_ = 0;
  force.begin();
  atom_virial.begin();
  for (auto& field : double_fields_)
    if (field.source == &Atom::force_per_atom || field.source == &Atom::virial_per_atom)
      field.valid = false;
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

template <typename T>
const std::vector<T>& Measure_Sample::read_field(
  GPU_Vector<T> Atom::* key,
  int method,
  int group,
  std::deque<Field<T>>& fields,
  std::vector<T>& host)
{
  if (method < 0)
    group = -1;
  Field<T>* match = nullptr;
  for (auto& field : fields)
    if (field.source == key && field.method == method && field.group == group) {
      match = &field;
      break;
    }
  if (!match) {
    fields.push_back({key, method, group, false, {}});
    match = &fields.back();
  }
  auto& values = match->values;
  if (match->valid)
    return values;
  if (method < 0) {
    gpu_->gather<T>(key, values, nullptr, &host, true);
  } else {
    const auto& full = read_field(key, -1, -1, fields, host);
    const auto& g = gpu_->groups()[method];
    const int count = g.cpu_size[group];
    const size_t n = gpu_->number_of_atoms();
    const size_t width = full.size() / n;
    values.resize(width * count);
    for (int i = 0; i < count; ++i) {
      const int id = g.cpu_contents[g.cpu_size_sum[group] + i];
      for (size_t d = 0; d < width; ++d)
        values[i + d * count] = full[id + d * n];
    }
  }
  match->valid = true;
  return values;
}

const std::vector<double>&
Measure_Sample::get(GPU_Vector<double> Atom::* key, int method, int group)
{
  return read_field(key, method, group, double_fields_, host_double_);
}

const std::vector<float>& Measure_Sample::get(GPU_Vector<float> Atom::* key, int method, int group)
{
  return read_field(key, method, group, float_fields_, host_float_);
}

Structure_Data Measure_Sample::structure_data(
  const Atom& atom, const Box&, int p, Structure_Data::Layout, bool bead)
{
  if (!gpu_)
    return search_.data(atom, bead);
  if (structure_cutoff > gpu_->cutoff())
    PRINT_INPUT_ERROR("Structure cutoff exceeds the partition neighbor radius.");
  if (search_.parts.empty())
    search_.parts = std::vector<Structure_Partition>(gpu_->number_of_partitions());
  auto& part = search_.parts[p];
  auto& local = gpu_->partition(p);
  part.partition = &local;
  part.cells.candidates = candidate_list(local.neighbor_manager, local.num_centers);
  part.cells.global_id = local.local_id.data();
  return {
    local.local_type, local.local_position, part.cells, local.atom.number_of_atoms, nullptr, &part};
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
