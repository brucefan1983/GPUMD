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
  devices_ = atoms.partitions();
  const auto& atom = atoms.global();
  direction_ = direction;
  selection_ = method < 0 ? nullptr : &groups[method];
  group_ = group;
  const bool all = selection_ && group < 0;
  groups_ = all ? selection_->number : 1;
  const int n = selection_ && !all ? selection_->cpu_size[group] : atom.number_of_atoms;
  if (!devices_) {
    single_.allocate(n, steps_, groups_, direction_ >= 0);
    if (mass_weighted && n) {
      single_.mass.resize(n);
      if (selection_) {
        const int offset = all ? 0 : selection_->cpu_size_sum[group];
        gpu_copy_mass<<<(n - 1) / 128 + 1, 128>>>(
          n, selection_->contents.data() + offset, atom.mass.data(), single_.mass.data());
        GPU_CHECK_KERNEL
      } else {
        single_.mass.copy_from_device(atom.mass.data());
      }
    }
    return;
  }
  const auto* mass = mass_weighted ? &atom.cpu_mass : nullptr;
  if (!selection_) {
    add_group(0, n, nullptr, mass);
    return;
  }
  const int first = all && direction_ >= 0 ? 1 : 0;
  for (int i = first; i < groups_; ++i) {
    const int id = all ? i : group;
    if (selection_->cpu_size[id])
      add_group(
        i,
        selection_->cpu_size[id],
        selection_->cpu_contents.data() + selection_->cpu_size_sum[id],
        mass);
  }
}

void CorrelationHistory::initialize(
  const Local_Atom_Range& atoms, int steps, const std::vector<int>& ids)
{
  steps_ = steps;
  devices_ = atoms.partitions();
  if (devices_) {
    add_group(0, ids.size(), ids.data(), nullptr);
  } else {
    ids_.resize(ids.size());
    ids_.copy_from_host(ids.data());
    single_.allocate(ids.size(), steps_, 1, false);
  }
}

void CorrelationHistory::add_group(
  int group, int n, const int* ids, const std::vector<double>* mass)
{
  const int count = devices_->number_of_partitions();
  for (int p = 0; p < count; ++p) {
    const int start = static_cast<size_t>(n) * p / count;
    const int end = static_cast<size_t>(n) * (p + 1) / count;
    if (start == end)
      continue;
    blocks_.emplace_back();
    auto& block = blocks_.back();
    block.device = devices_->device_id(p);
    block.stream = devices_->stream(p);
    block.group = group;
    gpu_detail::Device_Guard guard(block.device);
    auto& output = samples_.add(p, start, end, ids);
    output.stream = block.stream;
    block.allocate(output.size, steps_, 1, direction_ >= 0);
    if (mass) {
      std::vector<double> weights(block.count);
      for (size_t i = 0; i < block.count; ++i)
        weights[i] = (*mass)[samples_.ids[p][output.offset + i]];
      block.mass.resize(block.count);
      block.mass.copy_from_host(weights.data());
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 6); ++i)
      output.fields[i] = block.frame[i].data();
  }
}

const int* CorrelationHistory::selected_ids(int group) const
{
  if (!selection_)
    return ids_.data();
  return group < 0 ? nullptr : selection_->contents.data() + selection_->cpu_size_sum[group];
}

void CorrelationHistory::sample_partitions(int sample, bool position)
{
  const int step = sample % steps_;
  const auto field = position ? &Atom::unwrapped_position : &Atom::velocity_per_atom;
  devices_->sample_atoms(samples_, field, step, direction_ < 0 ? 0 : 3, direction_);
  if (sample < steps_ - 1)
    return;
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    if (position)
      block.series(0, 0, block.count).find_msd(steps_, step, block.stream);
    else if (direction_ >= 0)
      block.find_k(steps_, step, block.count, 0, 0);
    else
      block.series(0, 0, block.count).find_vac(steps_, step, block.mass.data(), block.stream);
  }
}

void CorrelationHistory::sample_position(const Atom& atom, int sample)
{
  if (devices_) {
    sample_partitions(sample, true);
    return;
  }
  if (!single_.count)
    return;
  const int step = sample % steps_;
  auto series = single_.series(0, 0, single_.count);
  series.store(step, atom.unwrapped_position, selected_ids(group_));
  if (sample < steps_ - 1)
    return;
  if (selection_ && group_ < 0) {
    gpu_find_msd_per_group<<<steps_, 128>>>(series, step, groups_, selection_->label.data());
    GPU_CHECK_KERNEL
  } else {
    series.find_msd(steps_, step);
  }
}

void CorrelationHistory::sample_velocity(const Atom& atom, int sample)
{
  if (devices_) {
    sample_partitions(sample, false);
    return;
  }
  const int step = sample % steps_;
  const bool all = selection_ && group_ < 0;
  const int first = all && direction_ >= 0 ? 1 : 0;
  for (int i = first; i < groups_; ++i) {
    const int n = all ? selection_->cpu_size[i] : single_.count;
    if (!n)
      continue;
    const int start = all ? selection_->cpu_size_sum[i] : 0;
    const size_t offset = size_t(start) * steps_;
    const size_t result = size_t(i) * steps_;
    const int* ids = selected_ids(all ? i : group_);
    if (direction_ >= 0) {
      single_.store_k(atom, direction_, n, offset + size_t(step) * n, ids);
      if (sample >= steps_ - 1)
        single_.find_k(steps_, step, n, offset, result);
    } else {
      auto series = single_.series(offset, result, n);
      series.store(step, atom.velocity_per_atom, ids);
      if (sample >= steps_ - 1) {
        const double* mass = single_.mass.size() ? single_.mass.data() + start : nullptr;
        series.find_vac(steps_, step, mass);
      }
    }
  }
}

void CorrelationHistory::read(std::initializer_list<std::vector<double>*> components)
{
  if (components.size() != (direction_ < 0 ? 3u : 4u))
    PRINT_INPUT_ERROR("Invalid number of correlation components.");
  const size_t size = size_t(steps_) * groups_;
  if (!devices_) {
    size_t offset = 0;
    for (auto* values : components) {
      values->resize(size);
      single_.sum.copy_to_host(values->data(), size, offset);
      offset += size;
    }
    return;
  }
  for (auto* values : components)
    values->assign(size, 0.0);
  const size_t width = steps_ * components.size();
  const size_t batch = devices_->number_of_partitions();
  GPU_Pinned_Vector<double> partial(width * std::min(batch, blocks_.size()));
  for (size_t start = 0; start < blocks_.size(); start += batch) {
    const size_t end = std::min(start + batch, blocks_.size());
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(block.device);
      block.sum.copy_to_host_async(partial.data() + (i - start) * width, block.stream);
    }
    for (size_t i = start; i < end; ++i) {
      auto& block = blocks_[i];
      gpu_detail::Device_Guard guard(block.device);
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
