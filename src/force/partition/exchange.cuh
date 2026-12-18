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

#pragma once

#include "partition.cuh"

struct PartitionRange {
  int src;
  int dst;
  int count;
};

inline PartitionRange
partition_range(const PartitionLayout& from, const PartitionLayout& to, bool inner, bool left)
{
  const int begin = to.num_owned();
  const int mid = inner ? to.inner_left.local_end : to.outer_left.local_end;
  const int end = inner ? to.num_centers() : to.num_local();
  const int dst = left ? begin : mid;
  const int count = (left ? mid : end) - dst;
  if (!to.num_owned() || !count)
    return {0, 0, 0};
  const int src = to.source_index(dst) - from.owned.global_offset;
  if (src < 0 || count < 0 || count > from.num_owned() - src)
    PRINT_INPUT_ERROR("Invalid partition field range.");
  return {src, dst, count};
}

namespace partition_detail
{
template <typename T>
struct Pair {
  T x, y;
};

template <typename T>
static __global__ void
pack_pair(PartitionRange a, PartitionRange b, const T* x, const T* y, Pair<T>* buf)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < a.count + b.count) {
    const int i = t < a.count ? a.src + t : b.src + (t - a.count);
    buf[t] = {x[i], y[i]};
  }
}

template <typename T>
static __global__ void unpack_pair(int first, int count, const Pair<T>* buf, T* x, T* y)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    x[first + i] = buf[i].x;
    y[first + i] = buf[i].y;
  }
}

static __global__ void reduce_fields(int devices, int count, const double* partial, double* sum)
{
  const int i = threadIdx.x;
  if (i < count) {
    double s = sum[i];
    for (int p = 0; p < devices; p++)
      s += partial[p * count + i];
    sum[i] = s;
  }
}
} // namespace partition_detail

template <typename T>
class PartitionExchange
{
  using Pair = partition_detail::Pair<T>;
  struct Channel {
    int device = -1;
    gpuStream_t stream = 0;
    gpuEvent_t ready = nullptr, sent = nullptr;
    GPU_Vector<Pair> send, recv;
    PartitionRange left{}, right{};
    int owned = 0, ghosts = 0;
    void select() const { CHECK(gpuSetDevice(device)); }

    void copy(const Channel& dest, void* target, const void* source, size_t bytes) const
    {
      if (device == dest.device)
        CHECK(gpuMemcpyAsync(target, source, bytes, gpuMemcpyDeviceToDevice, stream));
      else
        CHECK(gpuMemcpyPeerAsync(target, dest.device, source, device, bytes, stream));
    }
  };
  Channel channels[Partition::max_partitions];
  int active[Partition::max_partitions];
  int parts = 0, used = 0;
  GPU_Vector<double> partial;
  int prev(int p) const { return p == 0 ? parts - 1 : p - 1; }
  int next(int p) const { return p + 1 == parts ? 0 : p + 1; }

  void connect(int p, int device, gpuStream_t stream)
  {
    auto& c = channels[p];
    active[used++] = p;
    if (c.device >= 0 && c.device != device)
      PRINT_INPUT_ERROR("Partition device changed.");
    c.device = device;
    c.stream = stream;
    c.select();
    if (!c.ready) {
      CHECK(gpuEventCreateWithFlags(&c.ready, gpuEventDisableTiming));
      CHECK(gpuEventCreateWithFlags(&c.sent, gpuEventDisableTiming));
    }
  }

  void reserve_sum()
  {
    channels[root()].select();
    if (partial.device_id() != channels[root()].device || partial.size() < size_t(used) * 8)
      partial.resize(used * 8);
    CHECK(gpuSetDevice(0));
  }

public:
  ~PartitionExchange()
  {
    int current;
    CHECK(gpuGetDevice(&current));
    for (auto& c : channels)
      if (c.ready) {
        c.select();
        CHECK(gpuEventDestroy(c.ready));
        CHECK(gpuEventDestroy(c.sent));
      }
    CHECK(gpuSetDevice(current));
  }

  int root() const { return active[0]; }
  int field_count(int p) const { return channels[p].owned + channels[p].ghosts; }

  template <typename Grid>
  void prepare_sum(int count, const Grid& grid)
  {
    if (count < 1 || count > Partition::max_partitions)
      PRINT_INPUT_ERROR("Invalid partition reduction group size.");
    used = 0;
    for (int p = 0; p < count; ++p)
      connect(p, grid.device(p), grid.stream(p));
    reserve_sum();
  }

  void prepare(const Partition::Step& step)
  {
    const bool inner = step.depth() > 1;
    parts = step.num_partitions();
    used = 0;
    for (int p = 0; p < parts; p++) {
      Channel& c = channels[p];
      const auto& l = step.layout(p);
      c.owned = l.num_owned();
      if (!c.owned) {
        c.ghosts = 0;
        continue;
      }
      connect(p, step.device(p), step.stream(p));
      c.left = partition_range(l, step.layout(prev(p)), inner, false);
      c.right = partition_range(l, step.layout(next(p)), inner, true);
      c.ghosts = (inner ? l.num_centers() : l.num_local()) - c.owned;
      size_t send = c.left.count + c.right.count;
      if (c.send.size() < send)
        c.send.resize(send);
      if (c.recv.size() < size_t(c.ghosts))
        c.recv.resize(c.ghosts);
    }
    for (int k = 0; k < used; k++) {
      const int p = active[k];
      const auto& left = channels[prev(p)];
      const auto& right = channels[next(p)];
      const int incoming =
        (left.owned ? left.right.count : 0) + (right.owned ? right.left.count : 0);
      if (incoming != channels[p].ghosts)
        PRINT_INPUT_ERROR("Incomplete partition exchange.");
    }
    if (!used)
      PRINT_INPUT_ERROR("No atoms in partition exchange.");
    reserve_sum();
  }

  void exchange(T* const* x, T* const* y)
  {
    if (used < 2)
      return;
    for (int k = 0; k < used; k++) {
      const int p = active[k];
      auto& c = channels[p];
      c.select();
      CHECK(gpuEventRecord(c.ready, c.stream));
      const int n = c.left.count + c.right.count;
      if (n) {
        partition_detail::pack_pair<<<(n + 127) / 128, 128, 0, c.stream>>>(
          c.right, c.left, x[p], y[p], c.send.data());
        GPU_CHECK_KERNEL
      }
    }
    for (int k = 0; k < used; k++) {
      const int p = active[k];
      auto& c = channels[p];
      c.select();
      if (parts == 2) {
        auto& dst = channels[next(p)];
        const int n = c.left.count + c.right.count;
        if (n) {
          CHECK(gpuStreamWaitEvent(c.stream, dst.ready, 0));
          c.copy(dst, dst.recv.data(), c.send.data(), sizeof(Pair) * n);
        }
      } else {
        for (int side = 0; side < 2; side++) {
          const auto r = side ? c.right : c.left;
          if (!r.count)
            continue;
          auto& dst = channels[side ? next(p) : prev(p)];
          CHECK(gpuStreamWaitEvent(c.stream, dst.ready, 0));
          c.copy(
            dst,
            dst.recv.data() + (r.dst - dst.owned),
            c.send.data() + (side ? 0 : c.right.count),
            sizeof(Pair) * r.count);
        }
      }
      CHECK(gpuEventRecord(c.sent, c.stream));
    }
    for (int k = 0; k < used; k++) {
      const int p = active[k];
      auto& c = channels[p];
      if (!c.ghosts)
        continue;
      c.select();
      if (parts == 2) {
        CHECK(gpuStreamWaitEvent(c.stream, channels[next(p)].sent, 0));
      } else {
        if (channels[prev(p)].owned && channels[prev(p)].right.count)
          CHECK(gpuStreamWaitEvent(c.stream, channels[prev(p)].sent, 0));
        if (channels[next(p)].owned && channels[next(p)].left.count)
          CHECK(gpuStreamWaitEvent(c.stream, channels[next(p)].sent, 0));
      }
      partition_detail::unpack_pair<<<(c.ghosts + 127) / 128, 128, 0, c.stream>>>(
        c.owned, c.ghosts, c.recv.data(), x[p], y[p]);
      GPU_CHECK_KERNEL
    }
  }

  void sum(double* const* field, int start, int count)
  {
    if (used < 2)
      return;
    if (count < 1 || count > 8)
      PRINT_INPUT_ERROR("Invalid partition reduction size.");
    auto& r = channels[root()];
    double* result = field[root()] + start;
    for (int k = 1; k < used; k++) {
      const int p = active[k];
      auto& c = channels[p];
      c.select();
      c.copy(r, partial.data() + (k - 1) * count, field[p] + start, sizeof(double) * count);
      CHECK(gpuEventRecord(c.sent, c.stream));
    }
    r.select();
    for (int k = 1; k < used; k++)
      CHECK(gpuStreamWaitEvent(r.stream, channels[active[k]].sent, 0));
    partition_detail::reduce_fields<<<1, 32, 0, r.stream>>>(
      used - 1, count, partial.data(), result);
    GPU_CHECK_KERNEL
    for (int k = 1; k < used; k++) {
      const int p = active[k];
      r.copy(channels[p], field[p] + start, result, sizeof(double) * count);
    }
    CHECK(gpuEventRecord(r.ready, r.stream));
    for (int k = 1; k < used; k++) {
      auto& c = channels[active[k]];
      c.select();
      CHECK(gpuStreamWaitEvent(c.stream, r.ready, 0));
    }
  }
};
