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

#include "partition.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"

static __global__ void distribute_position(
  const int num_atoms_global,
  const size_t stride,
  const PartitionLayout layout,
  const int* cell_contents,
  const int* g_type_global,
  const double* g_position_global,
  int* g_type_local,
  double* g_position_local)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= layout.outer_right.local_end) {
    return;
  }
  const int global = cell_contents[layout.source_index(i)];
  g_type_local[i] = g_type_global[global];
  for (size_t d = 0; d < 3; ++d) {
    g_position_local[i + d * stride] = g_position_global[global + d * num_atoms_global];
  }
}

static __global__ void collect_properties(
  const int num_atoms_global,
  const size_t stride,
  const int num_owned,
  const int owned_begin,
  const int* cell_contents,
  const double* g_force_local,
  const double* g_potential_local,
  const double* g_virial_local,
  double* g_force_global,
  double* g_potential_global,
  double* g_virial_global)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_owned) {
    const int global = cell_contents[owned_begin + i];
    for (size_t d = 0; d < 3; ++d) {
      g_force_global[global + d * num_atoms_global] += g_force_local[i + d * stride];
    }
    g_potential_global[global] += g_potential_local[i];
    for (size_t d = 0; d < 9; ++d) {
      g_virial_global[global + d * num_atoms_global] += g_virial_local[i + d * stride];
    }
  }
}

void PartitionData::wait_local() const
{
  if (device) {
    CHECK(gpuSetDevice(device));
    CHECK(gpuEventRecord(ready, stream));
    CHECK(gpuSetDevice(0));
    CHECK(gpuStreamWaitEvent(transfer, ready, 0));
  }
}

void PartitionData::send(void* dst, const void* src, size_t bytes) const
{
  CHECK(gpuMemcpyPeerAsync(dst, device, src, 0, bytes, transfer));
}

void PartitionData::receive(void* dst, const void* src, size_t bytes) const
{
  CHECK(gpuMemcpyPeerAsync(dst, 0, src, device, bytes, stream));
}

int PartitionTransfer::Batch::active(int start) const
{
  for (int p = start; p < count_; ++p)
    if (include_empty_ || data_[p].layout.num_owned())
      return p;
  return -1;
}

int PartitionTransfer::Batch::first() const
{
  CHECK(gpuSetDevice(0));
  const int start = active(0);
  gpuEvent_t ready = nullptr;
  for (int p = start; p >= 0; p = active(p + 1)) {
    const auto& d = data_[p];
    if (!d.done)
      continue;
    if (!ready) {
      ready = d.done;
      CHECK(gpuEventRecord(ready, 0));
    }
    CHECK(gpuStreamWaitEvent(d.transfer, ready, 0));
  }
  return start;
}

int PartitionTransfer::Batch::next(int p) const
{
  auto& d = data_[p];
  if (d.done) {
    CHECK(gpuEventRecord(d.done, d.transfer));
    if (d.device) {
      CHECK(gpuSetDevice(d.device));
      CHECK(gpuStreamWaitEvent(d.stream, d.done, 0));
      CHECK(gpuSetDevice(0));
    }
  }
  const int next = active(p + 1);
  if (next < 0) {
    for (int q = active(0); q >= 0; q = active(q + 1))
      if (data_[q].done)
        CHECK(gpuStreamWaitEvent(0, data_[q].done, 0));
  }
  return next;
}

void PartitionTransfer::distribute(
  int num_atoms,
  int num_partitions,
  const GPU_Vector<int>& order,
  const AtomArrays& global,
  PartitionData* data)
{
  Batch batch(num_partitions, data);
  for (int p = batch.first(); p >= 0; p = batch.next(p)) {
    auto& d = data[p];
    const size_t count = d.layout.num_local();
    const size_t stride = d.type.size();
    if (count > stride || (d.device && (count > d.types.size() || 3 * stride > d.buffer.size())))
      PRINT_INPUT_ERROR("Insufficient partition buffer for local atoms.");
    distribute_position<<<(count - 1) / 64 + 1, 64, 0, d.transfer>>>(
      num_atoms,
      stride,
      d.layout,
      order.data(),
      global.type.data(),
      global.position.data(),
      d.device ? d.types.data() : d.type.data(),
      d.device ? d.buffer.data() : d.position.data());
    GPU_CHECK_KERNEL
    if (d.device) {
      d.wait_local();
      d.send(d.type.data(), d.types.data(), count * sizeof(int));
      for (size_t k = 0; k < 3; ++k)
        d.send(
          d.position.data() + k * stride, d.buffer.data() + k * stride, count * sizeof(double));
    }
  }
}

void PartitionTransfer::collect(
  int num_atoms,
  int num_partitions,
  const GPU_Vector<int>& order,
  PartitionData* data,
  const AtomArrays& global)
{
  Batch batch(num_partitions, data);
  for (int p = batch.first(); p >= 0; p = batch.next(p)) {
    auto& d = data[p];
    const size_t count = d.layout.num_owned();
    const size_t stride = d.potential.size();
    if (count > stride || (d.device && 13 * count > d.buffer.size()))
      PRINT_INPUT_ERROR("Insufficient partition buffer for owned atoms.");
    double* buffer = d.buffer.data();
    if (d.device) {
      CHECK(gpuSetDevice(d.device));
      const size_t bytes = sizeof(double) * count;
      d.receive(buffer, d.potential.data(), bytes);
      for (size_t k = 0; k < 3; ++k)
        d.receive(buffer + (1 + k) * count, d.force.data() + k * stride, bytes);
      for (size_t k = 0; k < 9; ++k)
        d.receive(buffer + (4 + k) * count, d.virial.data() + k * stride, bytes);
      d.wait_local();
    }
    collect_properties<<<(count - 1) / 64 + 1, 64, 0, d.transfer>>>(
      num_atoms,
      d.device ? count : stride,
      count,
      d.layout.owned.global_offset,
      order.data(),
      d.device ? buffer + count : d.force.data(),
      d.device ? buffer : d.potential.data(),
      d.device ? buffer + 4 * count : d.virial.data(),
      global.force.data(),
      global.potential.data(),
      global.virial.data());
    GPU_CHECK_KERNEL
  }
}

static __global__ void gather_field(
  int count,
  int offset,
  const int* order,
  const float* local,
  float* global,
  GatherMode mode,
  int num_atoms,
  int components)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const int id = order ? order[offset + i] : i;
    for (int d = 0; d < components; ++d) {
      const size_t src = i + static_cast<size_t>(d) * count;
      const size_t dst = id + static_cast<size_t>(d) * num_atoms;
      if (mode == GatherMode::Add)
        global[dst] += local[src];
      else
        global[dst] = local[src];
    }
  }
}

static __global__ void scatter_scalar(
  int count, PartitionLayout layout, const int* order, const float* global, float* local)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    local[i] = global[order ? order[layout.source_index(i)] : i];
}

static void prepare_field_transfer(
  int num_atoms,
  int count,
  PartitionData& data,
  const GPU_Vector<float>& global,
  const GPU_Vector<float>& local,
  GPU_Vector<float>& staging,
  int components = 1)
{
  const int device = local.device_id();
  const bool partitioned = data.type.size() != 0;
  if (
    components < 1 || global.device_id() != 0 ||
    global.size() / components < static_cast<size_t>(num_atoms) ||
    local.size() / components < static_cast<size_t>(count) ||
    device != (partitioned ? data.type.device_id() : 0)) {
    PRINT_INPUT_ERROR("Invalid partition field buffer size or device.");
  }
  if (partitioned && global.data() == local.data())
    PRINT_INPUT_ERROR("Partitioned field transfers require distinct local and global buffers.");
  if (device != 0) {
    const size_t required =
      components == 1 ? data.layout.num_centers() : static_cast<size_t>(count) * components;
    if (staging.size() < required)
      staging.resize(required);
  }
}

void PartitionTransfer::gather_owned(
  int num_atoms,
  const int* order,
  PartitionData& data,
  const GPU_Vector<float>& local,
  GPU_Vector<float>& global,
  GatherMode mode,
  int components)
{
  const int count = data.layout.num_owned();
  prepare_field_transfer(num_atoms, count, data, global, local, data.scalar, components);
  const float* source = local.data();
  if (local.device_id() != 0) {
    CHECK(gpuSetDevice(data.device));
    data.receive(data.scalar.data(), source, sizeof(float) * count * components);
    data.wait_local();
    source = data.scalar.data();
  }
  gather_field<<<(count - 1) / 128 + 1, 128, 0, data.transfer>>>(
    count,
    data.layout.owned.global_offset,
    order,
    source,
    global.data(),
    mode,
    num_atoms,
    components);
  GPU_CHECK_KERNEL
}

void PartitionTransfer::scatter_centers(
  int num_atoms,
  const int* order,
  PartitionData& data,
  const GPU_Vector<float>& global,
  GPU_Vector<float>& local)
{
  const int count = data.layout.num_centers();
  prepare_field_transfer(num_atoms, count, data, global, local, data.scalar);
  float* target = local.device_id() == 0 ? local.data() : data.scalar.data();
  scatter_scalar<<<(count - 1) / 128 + 1, 128, 0, data.transfer>>>(
    count, data.layout, order, global.data(), target);
  GPU_CHECK_KERNEL
  if (data.device) {
    data.wait_local();
    data.send(local.data(), target, sizeof(float) * count);
  }
}
