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

void Correlation_Series::find_msd(int steps, int step) const
{
  correlate<<<steps, 128>>>(*this, step, true, nullptr);
  GPU_CHECK_KERNEL
}

void Correlation_Series::find_vac(int steps, int step, const double* mass) const
{
  correlate<<<steps, 128>>>(*this, step, false, mass);
  GPU_CHECK_KERNEL
}

Correlation_Series CorrelationHistory::Block::series(size_t steps)
{
  return {
    static_cast<int>(count),
    frame[0].data(),
    frame[1].data(),
    frame[2].data(),
    sum.data(),
    sum.data() + steps,
    sum.data() + 2 * steps};
}

void CorrelationHistory::initialize(
  MultiGPU& devices,
  int steps,
  const std::vector<Group>& groups,
  int method,
  int group,
  const std::vector<double>* mass,
  int direction)
{
  steps_ = steps;
  direction_ = direction;
  if (method < 0) {
    add_group(devices, 0, devices.number_of_atoms(), nullptr, mass);
    return;
  }
  const Group& g = groups[method];
  groups_ = group < 0 ? g.number : 1;
  const int first = group < 0 && direction_ >= 0 ? 1 : 0;
  for (int i = first; i < groups_; ++i) {
    const int id = group < 0 ? i : group;
    if (g.cpu_size[id])
      add_group(devices, i, g.cpu_size[id], g.cpu_contents.data() + g.cpu_size_sum[id], mass);
  }
}

void CorrelationHistory::initialize(MultiGPU& devices, int steps, const std::vector<int>& ids)
{
  steps_ = steps;
  add_group(devices, 0, ids.size(), ids.data(), nullptr);
}

void CorrelationHistory::add_group(
  MultiGPU& devices, int group, int n, const int* ids, const std::vector<double>* mass)
{
  const int count = devices.number_of_partitions();
  for (int p = 0; p < count; ++p) {
    const int start = static_cast<size_t>(n) * p / count;
    const int end = static_cast<size_t>(n) * (p + 1) / count;
    if (start == end) {
      continue;
    }
    blocks_.emplace_back();
    auto& block = blocks_.back();
    block.device = devices.device_id(p);
    block.group = group;
    gpu_detail::Device_Guard guard(block.device);
    auto& output = samples_.add(p, start, end, ids);
    block.count = output.size;
    if (mass) {
      std::vector<double> weights(block.count);
      for (int i = start; i < end; ++i)
        weights[i - start] = (*mass)[ids ? ids[i] : i];
      block.mass.resize(block.count);
      block.mass.copy_from_host(weights.data());
    }
    for (int i = 0; i < (direction_ < 0 ? 3 : 6); ++i) {
      block.frame[i].resize(block.count * steps_);
      output.fields[i] = block.frame[i].data();
    }
    block.sum.resize(static_cast<size_t>(steps_) * (direction_ < 0 ? 3 : 4), 0.0);
  }
}

void CorrelationHistory::sample_position(MultiGPU& devices, int sample)
{
  const int step = sample % steps_;
  devices.sample_atoms(samples_, &Atom::unwrapped_position, step);
  if (sample < steps_ - 1)
    return;
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    block.series(steps_).find_msd(steps_, step);
  }
}

void CorrelationHistory::sample_velocity(MultiGPU& devices, int sample)
{
  const int step = sample % steps_;
  devices.sample_atoms(
    samples_, &Atom::velocity_per_atom, step, direction_ < 0 ? 0 : 3, direction_);
  if (sample < steps_ - 1)
    return;
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    if (direction_ >= 0) {
      block.find_k(steps_, step);
    } else {
      block.series(steps_).find_vac(steps_, step, block.mass.data());
    }
  }
}

void CorrelationHistory::read(std::initializer_list<Component> components)
{
  if (steps_ == 0) {
    for (auto field : components)
      field.single.copy_to_host(field.output.data());
    return;
  }
  if (components.size() != (direction_ < 0 ? 3u : 4u))
    PRINT_INPUT_ERROR("Invalid number of correlation components.");
  for (auto field : components)
    field.output.assign(static_cast<size_t>(steps_) * groups_, 0.0);
  partial_.resize(steps_ * components.size());
  for (auto& block : blocks_) {
    gpu_detail::Device_Guard guard(block.device);
    block.sum.copy_to_host(partial_.data());
    const size_t start = static_cast<size_t>(block.group) * steps_;
    const double* values = partial_.data();
    for (auto field : components) {
      for (int i = 0; i < steps_; ++i)
        field.output[start + i] += values[i];
      values += steps_;
    }
  }
}
