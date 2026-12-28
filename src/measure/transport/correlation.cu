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

#include "correlation.cuh"
#include <algorithm>

static __global__ void store_frame(
  int n, const int* ids, size_t stride, const double* data, double* x, double* y, double* z)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int j = ids ? ids[i] : i;
    x[i] = data[j];
    y[i] = data[stride + j];
    z[i] = data[2 * stride + j];
  }
}

void Correlation_Series::store(int step, const GPU_Vector<double>& values, const int* ids) const
{
  if (!count)
    return;
  const size_t offset = static_cast<size_t>(step) * count;
  store_frame<<<(count - 1) / 128 + 1, 128>>>(
    count, ids, values.size() / 3, values.data(), x + offset, y + offset, z + offset);
  GPU_CHECK_KERNEL
}

static __global__ void
correlate(Correlation_Series series, int step, bool displacement, const double* mass)
{
  const int tid = threadIdx.x;
  const int frame = blockIdx.x;
  const size_t current = static_cast<size_t>(step) * series.count;
  const size_t other = static_cast<size_t>(frame) * series.count;
  double x = 0.0, y = 0.0, z = 0.0;
  if (displacement) {
    for (int i = tid; i < series.count; i += 128) {
      const double dx = series.x[current + i] - series.x[other + i];
      const double dy = series.y[current + i] - series.y[other + i];
      const double dz = series.z[current + i] - series.z[other + i];
      x += dx * dx;
      y += dy * dy;
      z += dz * dz;
    }
  } else if (mass) {
    for (int i = tid; i < series.count; i += 128) {
      x += mass[i] * series.x[current + i] * series.x[other + i];
      y += mass[i] * series.y[current + i] * series.y[other + i];
      z += mass[i] * series.z[current + i] * series.z[other + i];
    }
  } else {
    for (int i = tid; i < series.count; i += 128) {
      x += series.x[current + i] * series.x[other + i];
      y += series.y[current + i] * series.y[other + i];
      z += series.z[current + i] * series.z[other + i];
    }
  }

  __shared__ double sx[128], sy[128], sz[128];
  sx[tid] = x;
  sy[tid] = y;
  sz[tid] = z;
  __syncthreads();
  for (int offset = 64; offset > 0; offset >>= 1) {
    if (tid < offset) {
      sx[tid] += sx[tid + offset];
      sy[tid] += sy[tid + offset];
      sz[tid] += sz[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int lag = frame <= step ? step - frame : step + gridDim.x - frame;
    series.sum_x[lag] += sx[0];
    series.sum_y[lag] += sy[0];
    series.sum_z[lag] += sz[0];
  }
}

void Correlation_Series::find_msd(int steps, int step, gpuStream_t stream) const
{
  correlate<<<steps, 128, 0, stream>>>(*this, step, true, nullptr);
  GPU_CHECK_KERNEL
}

void Correlation_Series::find_vac(int steps, int step, const double* mass, gpuStream_t stream) const
{
  correlate<<<steps, 128, 0, stream>>>(*this, step, false, mass);
  GPU_CHECK_KERNEL
}

static __global__ void gpu_copy_mass(
  const int num_atoms, const int* g_group_contents, const double* g_mass_i, double* g_mass_o)
{
  const int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < num_atoms) {
    g_mass_o[n] = g_mass_i[g_group_contents[n]];
  }
}

static __global__ void
gpu_find_msd_per_group(Correlation_Series series, int step, int num_groups, const int* group_ids)
{
  const int frame = blockIdx.x;
  const size_t current = static_cast<size_t>(step) * series.count;
  const size_t other = static_cast<size_t>(frame) * series.count;
  const int lag = frame <= step ? step - frame : step + gridDim.x - frame;
  for (int i = threadIdx.x; i < series.count; i += blockDim.x) {
    const int group = group_ids[i];
    if (group < 0 || group >= num_groups)
      continue;
    const size_t offset = static_cast<size_t>(group) * gridDim.x + lag;
    const double dx = series.x[current + i] - series.x[other + i];
    const double dy = series.y[current + i] - series.y[other + i];
    const double dz = series.z[current + i] - series.z[other + i];
    atomicAdd(&series.sum_x[offset], dx * dx);
    atomicAdd(&series.sum_y[offset], dy * dy);
    atomicAdd(&series.sum_z[offset], dz * dz);
  }
}

void CorrelationHistory::Block::allocate(size_t n, int steps, int groups, bool heat)
{
  count = n;
  for (int i = 0; i < (heat ? 6 : 3); ++i)
    frame[i].resize(n * steps);
  sum.resize(size_t(steps) * groups * (heat ? 4 : 3), 0.0);
}

Correlation_Series CorrelationHistory::Block::series(size_t offset, size_t result, int n)
{
  const size_t stride = sum.size() / 3;
  return {
    n,
    frame[0].data() + offset,
    frame[1].data() + offset,
    frame[2].data() + offset,
    sum.data() + result,
    sum.data() + result + stride,
    sum.data() + result + 2 * stride};
}

void CorrelationHistory::Block::load_mass(const Atom& atom, const int* ids)
{
  mass.resize(count);
  if (ids) {
    gpu_copy_mass<<<(count - 1) / 128 + 1, 128>>>(count, ids, atom.mass.data(), mass.data());
    GPU_CHECK_KERNEL
  } else {
    mass.copy_from_device(atom.mass.data());
  }
}

void CorrelationHistory::Block::read(
  std::initializer_list<std::vector<double>*> components, size_t size)
{
  size_t offset = 0;
  for (auto* values : components) {
    values->resize(size);
    sum.copy_to_host(values->data(), size, offset);
    offset += size;
  }
}

void CorrelationHistory::initialize(
  const Local_Atom_Range& atoms,
  int steps,
  const std::vector<Group>& groups,
  int method,
  int group,
  bool mass_weighted,
  int direction)
{
  steps_ = steps;
  origins_ = 0;
  direction_ = direction;
  all_groups_ = method >= 0 && group < 0 ? &groups[method] : nullptr;
  devices_ = atoms.partitions();
  const int n = atoms.number_of_atoms();
  if (devices_) {
    initialize_blocks(groups, method, group, mass_weighted ? &atoms.global().cpu_mass : nullptr);
    return;
  }
  selected_ = all_groups_ ? Group_Selection{n, all_groups_->contents.data()}
                          : select_group(n, groups, method, group);
  const int skipped = first_group() ? all_groups_->cpu_size[0] : 0;
  single_.allocate(selected_.count - skipped, steps, group_count(), direction >= 0);
  if (mass_weighted && single_.count)
    single_.load_mass(atoms.global(), selected_.ids ? selected_.ids + skipped : nullptr);
}

void CorrelationHistory::initialize(
  const Local_Atom_Range& atoms, int steps, const std::vector<int>& ids)
{
  steps_ = steps;
  origins_ = 0;
  devices_ = atoms.partitions();
  if (devices_) {
    add_group(0, ids.size(), ids.data(), nullptr);
    return;
  }
  ids_.assign(ids);
  selected_ = {int(ids.size()), ids_.data()};
  single_.allocate(ids.size(), steps, 1, false);
}

void CorrelationHistory::Block::correlate(
  bool position, int direction, int steps, int step, int n, size_t start, size_t result)
{
  const size_t offset = start * steps;
  if (position)
    series(offset, result, n).find_msd(steps, step, stream);
  else if (direction >= 0)
    find_k(steps, step, n, offset, result);
  else
    series(offset, result, n)
      .find_vac(steps, step, mass.size() ? mass.data() + start : nullptr, stream);
}

void CorrelationHistory::sample(const Atom& atom, int sample, bool position)
{
  const int step = sample % steps_;
  const bool ready = sample >= steps_ - 1;
  if (ready)
    ++origins_;
  if (devices_) {
    sample_blocks(position, step, ready);
    return;
  }
  const auto field = position ? &Atom::unwrapped_position : &Atom::velocity_per_atom;
  if (position && all_groups_) {
    if (!single_.count)
      return;
    auto series = single_.series(0, 0, single_.count);
    series.store(step, atom.*field, nullptr);
    if (ready) {
      gpu_find_msd_per_group<<<steps_, 128>>>(
        series, step, group_count(), all_groups_->label.data());
      GPU_CHECK_KERNEL
    }
    return;
  }
  size_t start = 0;
  for (int i = first_group(); i < group_count(); ++i) {
    const int n = all_groups_ ? all_groups_->cpu_size[i] : selected_.count;
    if (!n)
      continue;
    const size_t offset = start * steps_;
    const size_t result = size_t(i) * steps_;
    const int* ids = all_groups_ ? all_groups_->ids(i) : selected_.ids;
    if (direction_ >= 0)
      single_.store_k(atom, direction_, n, offset + size_t(step) * n, ids);
    else
      single_.series(offset, result, n).store(step, atom.*field, ids);
    if (ready)
      single_.correlate(position, direction_, steps_, step, n, start, result);
    start += n;
  }
}

void CorrelationHistory::read(std::initializer_list<std::vector<double>*> components)
{
  if (components.size() != (direction_ < 0 ? 3u : 4u))
    PRINT_INPUT_ERROR("Invalid number of correlation components.");
  const size_t size = size_t(steps_) * group_count();
  if (devices_)
    read_blocks(components, size);
  else
    single_.read(components, size);
}

void CorrelationHistory::initialize_blocks(
  const std::vector<Group>& groups, int method, int group, const std::vector<double>* mass)
{
  if (method < 0) {
    add_group(0, devices_->number_of_atoms(), nullptr, mass);
    return;
  }
  const auto& selection = groups[method];
  for (int i = first_group(); i < group_count(); ++i) {
    const int label = all_groups_ ? i : group;
    if (selection.cpu_size[label])
      add_group(
        i,
        selection.cpu_size[label],
        selection.cpu_contents.data() + selection.cpu_size_sum[label],
        mass);
  }
}

void CorrelationHistory::add_group(
  int group, int n, const int* ids, const std::vector<double>* mass)
{
  const int count = devices_->number_of_partitions();
  samples_.ids.resize(count);
  for (int p = 0; p < count; ++p) {
    const int start = static_cast<size_t>(n) * p / count;
    const int end = static_cast<size_t>(n) * (p + 1) / count;
    if (start == end)
      continue;
    blocks_.emplace_back();
    auto& block = blocks_.back();
    block.stream = devices_->stream(p);
    block.group = group;
    gpu_detail::Device_Guard guard(devices_->device_id(p));
    auto& selected = samples_.ids[p];
    block.allocate(end - start, steps_, 1, direction_ >= 0);
    block.output = {p, selected.size(), block.count, {}};
    for (int i = start; i < end; ++i)
      selected.push_back(ids ? ids[i] : i);
    if (mass) {
      std::vector<double> weights(block.count);
      for (size_t i = 0; i < block.count; ++i)
        weights[i] = (*mass)[selected[block.output.offset + i]];
      block.mass.assign(weights);
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 6); ++i)
      block.output.fields[i] = block.frame[i].data();
  }
}

void CorrelationHistory::sample_blocks(bool position, int step, bool ready)
{
  const auto field = position ? &Atom::unwrapped_position : &Atom::velocity_per_atom;
  if (blocks_.empty())
    return;
  devices_->sample_atoms(samples_, field, direction_);
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
    devices_->store_sample(samples_, block.output, step);
    if (ready)
      block.correlate(position, direction_, steps_, step, block.count, 0, 0);
  }
}

void CorrelationHistory::read_blocks(
  std::initializer_list<std::vector<double>*> components, size_t size)
{
  for (auto* values : components)
    values->assign(size, 0.0);
  const size_t width = steps_ * components.size();
  const size_t batch = devices_->number_of_partitions();
  GPU_Pinned_Vector<double> partial(width * std::min(batch, blocks_.size()));
  for (size_t start = 0; start < blocks_.size(); start += batch) {
    const size_t end = std::min(start + batch, blocks_.size());
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
      block.sum.copy_to_host_async(partial.data() + (i - start) * width, block.stream);
    }
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(devices_->device_id(block.output.partition));
      CHECK(gpuStreamSynchronize(block.stream));
      const size_t offset = static_cast<size_t>(block.group) * steps_;
      const double* source = partial.data() + (i - start) * width;
      for (auto* values : components) {
        for (int j = 0; j < steps_; ++j)
          (*values)[offset + j] += source[j];
        source += steps_;
      }
    }
  }
}
