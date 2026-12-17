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

#include "force/partition/distributed_fft.cuh"
#include "pppm_mesh.cuh"
#include "pppm_weights.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
constexpr int threads = 128;

__host__ __device__ int plane_owner(int center, int size, int partitions)
{
  return ((static_cast<long long>(center) + 1) * partitions - 1) / size;
}

struct Mesh {
  int k[3];
  int axis;
  int partitions;

  __device__ int owner(const float* s) const
  {
    const int size = k[axis];
    const int j = static_cast<int>(s[axis] + 0.5f);
    const int center = j >= size ? 0 : j;
    return plane_owner(center, size, partitions);
  }
};

struct Route {
  float s[3];
  int slot;
};

struct Counts {
  int count[Partition::max_partitions];
  int invalid;
  double sum;
};

struct Offsets {
  int begin[Partition::max_partitions];
};

__global__ void classify(
  int owned,
  size_t stride,
  const double* position,
  const float* charge,
  Box box,
  Mesh mesh,
  Route* routes,
  Counts* counts)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = threadIdx.x;
  __shared__ double sum[threads];
  __shared__ int slots[Partition::max_partitions];
  if (t < mesh.partitions)
    slots[t] = 0;
  __syncthreads();
  sum[t] = 0.0;
  Route route{};
  int target = 0;
  if (i < owned) {
    const double x = position[i];
    const double y = position[i + stride];
    const double z = position[i + 2 * stride];
    for (int d = 0; d < 3; ++d) {
      const double* h = box.cpu_h + 9 + 3 * d;
      double f = h[0] * x + h[1] * y + h[2] * z;
      if (f < 0.0 || f >= 1.0)
        f -= floor(f);
      if (!(f >= 0.0 && f <= 1.0)) {
        atomicExch(&counts->invalid, 1);
        f = 0.0;
      }
      route.s[d] = static_cast<float>(f * mesh.k[d]);
    }
    target = mesh.owner(route.s);
    route.slot = atomicAdd(slots + target, 1);
    sum[t] = charge[i];
  }
  __syncthreads();
  if (t < mesh.partitions && slots[t])
    slots[t] = atomicAdd(counts->count + t, slots[t]);
  for (int offset = threads / 2; offset; offset /= 2) {
    if (t < offset)
      sum[t] += sum[t + offset];
    __syncthreads();
  }
  if (t == 0)
    atomicAdd(&counts->sum, sum[0]);
  if (i < owned) {
    route.slot += slots[target];
    routes[i] = route;
  }
}

__global__ void pack(
  int owned,
  int p,
  int local,
  Mesh mesh,
  Offsets offsets,
  const Route* routes,
  float mean,
  float* charge,
  PPPMMesh::Particle* particles,
  PPPMMesh::Particle* outgoing,
  int* index)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned)
    return;
  const auto route = routes[i];
  const int target = mesh.owner(route.s);
  const int slot = offsets.begin[target] + route.slot;
  const float q = charge[i] - mean;
  charge[i] = q;
  const PPPMMesh::Particle record{{route.s[0], route.s[1], route.s[2]}, q};
  if (target == p) {
    particles[slot] = record;
    index[slot] = i;
  } else {
    outgoing[slot] = record;
    index[local + slot] = i;
  }
}

__device__ int wrap_index(int i, int n)
{
  if (n == 1)
    return 0;
  return i < 0 ? i + n : (i >= n ? i - n : i);
}

struct Stencil {
  int x[5], y[5], z;
  float wx[5], wy[5], wz[5];

  __device__ Stencil(const float* s, int axis, int nx, int ny, int nz, int begin)
  {
    const float sx = s[(axis + 1) % 3];
    const float sy = s[(axis + 2) % 3];
    const float sz = s[axis];
    const int ix = static_cast<int>(sx + 0.5f);
    const int iy = static_cast<int>(sy + 0.5f);
    const int iz = static_cast<int>(sz + 0.5f);
    pppm_weights(sx - ix, sy - iy, sz - iz, wx, wy, wz);
    for (int i = 0; i < 5; ++i) {
      x[i] = wrap_index((ix == nx ? 0 : ix) + i - 2, nx);
      y[i] = wrap_index((iy == ny ? 0 : iy) + i - 2, ny);
    }
    z = (iz == nz ? 0 : iz) - begin;
  }

  __device__ int layer(int k, int nz, int count, bool& local) const
  {
    int index = z + k - 2;
    if (count == nz)
      index = wrap_index(index, nz);
    local = index >= 0 && index < count;
    if (local)
      return index;
    return index < 0 ? index + 2 : index - count + 2;
  }
};

__global__ void clear_charge_grid(size_t n, gpufftComplex* grid, size_t extra, float* halo)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    grid[i] = {0.0f, 0.0f};
  if (i < extra)
    halo[i] = 0.0f;
}

__global__ void deposit_charge(
  int n,
  const PPPMMesh::Particle* particles,
  int axis,
  int nx,
  int ny,
  int nz,
  FFTLayout::Slab slab,
  gpufftComplex* grid,
  float* halo)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const auto particle = particles[i];
  const Stencil stencil(particle.s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  for (int k = 0; k < 5; ++k) {
    bool local;
    const size_t base = stencil.layer(k, nz, slab.count, local) * plane;
    for (int j = 0; j < 5; ++j) {
      const size_t row = base + static_cast<size_t>(stencil.y[j]) * nx;
      for (int m = 0; m < 5; ++m) {
        const size_t index = row + stencil.x[m];
        const float weight = stencil.wx[m] * stencil.wy[j] * stencil.wz[k];
        float* dest = local ? &grid[index].x : halo + index;
        atomicAdd(dest, particle.q * weight);
      }
    }
  }
}

__global__ void add_plane(size_t size, const float* values, gpufftComplex* grid)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size)
    grid[i].x += values[i];
}

__global__ void
pack_plane(size_t plane, size_t stride, int fields, const gpufftComplex* grid, float* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < plane) {
    for (int f = 0; f < fields; ++f)
      buffer[f * plane + i] = grid[f * stride + i].x;
  }
}

template <int fields>
__global__ void interpolate_fields(
  PPPMMesh::Tasks tasks,
  int axis,
  int nx,
  int ny,
  int nz,
  FFTLayout::Slab slab,
  const gpufftComplex* grid,
  const float* halo,
  float* result)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tasks.local + tasks.imported)
    return;
  const Stencil stencil(tasks.particles[i].s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  float values[fields] = {};
  for (int k = 0; k < 5; ++k) {
    bool local;
    const int layer = stencil.layer(k, nz, slab.count, local);
    const size_t base = layer * plane * (local ? 1 : fields);
    for (int j = 0; j < 5; ++j) {
      const size_t row = base + static_cast<size_t>(stencil.y[j]) * nx;
      for (int m = 0; m < 5; ++m) {
        const size_t index = row + stencil.x[m];
        const float weight = stencil.wx[m] * stencil.wy[j] * stencil.wz[k];
#pragma unroll
        for (int f = 0; f < fields; ++f) {
          const float value = local ? grid[f * slab.elements + index].x : halo[f * plane + index];
          values[f] += weight * value;
        }
      }
    }
  }
  float* out = i < tasks.local ? result + static_cast<size_t>(tasks.local_index[i]) * fields
                               : tasks.replies + static_cast<size_t>(i - tasks.local) * fields;
  for (int f = 0; f < fields; ++f)
    out[f] = values[f];
}

__global__ void
scatter_fields(int count, int fields, const int* index, const float* values, float* result)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    for (int d = 0; d < fields; ++d)
      result[static_cast<size_t>(index[i]) * fields + d] =
        values[static_cast<size_t>(i) * fields + d];
  }
}

template <typename T>
void reserve(GPU_Vector<T>& buffer, size_t size)
{
  if (size > buffer.size())
    buffer.resize(size + size / 10);
}
} // namespace

struct PPPMMesh::Workspace {
  int device;
  gpuEvent_t copied;
  Counts* host;
  int local, sent, imported;
  GPU_Vector<Counts> counts;
  GPU_Vector<Route> routes;
  GPU_Vector<Particle> outgoing, particles;
  GPU_Vector<int> index;
  GPU_Vector<float> replies, returned;
  GPU_Vector<float> halo, inbox;
};

PPPMMesh::PPPMMesh() = default;
PPPMMesh::~PPPMMesh() { clear(); }

void PPPMMesh::clear()
{
  if (work_.empty())
    return;
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (auto& w : work_) {
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventDestroy(w.copied));
    CHECK(gpuFreeHost(w.host));
  }
  work_.clear();
  layout_.reset();
  faces_.clear();
  CHECK(gpuSetDevice(previous));
}

void PPPMMesh::route(
  Partition::Step& step,
  const FFTLayout& layout,
  const Box& box,
  int fields,
  const Input* input,
  bool neutralize)
{
  const int count = step.num_partitions();
  if (pending_ || count != layout.partitions() || fields < 1)
    PRINT_INPUT_ERROR("Invalid PPPM mesh layout, field count or unfinished exchange.");
  if (static_cast<int>(work_.size()) != count || work_.back().device != step.device(count - 1)) {
    clear();
    work_.resize(count);
    for (int p = 0; p < count; ++p) {
      auto& w = work_[p];
      w.device = step.device(p);
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventCreateWithFlags(&w.copied, gpuEventDisableTiming));
      CHECK(gpuHostAlloc(reinterpret_cast<void**>(&w.host), sizeof(Counts), gpuHostAllocDefault));
      w.counts.resize(1);
    }
  }
  Mesh mesh{{}, layout.axis(2), count};
  for (int d = 0; d < 3; ++d)
    mesh.k[layout.axis(d)] = layout.extent(d);

  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    const auto& src = input[p];
    if (!src.owned) {
      *w.host = {};
      continue;
    }
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    reserve(w.routes, src.owned);
    w.counts.fill_async(Counts{}, stream);
    classify<<<(src.owned - 1) / threads + 1, threads, 0, stream>>>(
      src.owned, src.stride, src.position, src.charge, box, mesh, w.routes.data(), w.counts.data());
    GPU_CHECK_KERNEL
    w.counts.copy_to_host_async(w.host, stream);
  }

  step.wait();
  double sum = 0.0;
  long long total = 0;
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    if (w.host->invalid)
      PRINT_INPUT_ERROR("Non-finite position in PPPM mesh.");
    sum += w.host->sum;
    total += input[p].owned;
    w.local = w.host->count[p];
    w.sent = w.imported = 0;
  }
  if (!std::isfinite(sum))
    PRINT_INPUT_ERROR("Nonfinite PPPM charge sum.");
  if (total < 1 || total > std::numeric_limits<int>::max())
    PRINT_INPUT_ERROR("Invalid number of owned PPPM atoms.");
  const float mean = neutralize ? static_cast<float>(sum / total) : 0.0f;

  prepare_faces(layout, fields);
  fields_ = fields;
  deposited_ = false;
  transfers_.clear();
  Offsets offsets[Partition::max_partitions] = {};
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    for (int q = 0; q < count; ++q) {
      const int n = w.host->count[q];
      if (p == q || !n)
        continue;
      offsets[p].begin[q] = w.sent;
      transfers_.push_back({p, q, w.sent, work_[q].imported, n});
      w.sent += n;
      work_[q].imported += n;
    }
  }

  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    const auto& src = input[p];
    reserve(w.particles, w.local + w.imported);
    reserve(w.outgoing, w.sent);
    reserve(w.index, src.owned);
    reserve(w.replies, static_cast<size_t>(w.imported) * fields);
    reserve(w.returned, static_cast<size_t>(w.sent) * fields);
    if (!src.owned)
      continue;
    pack<<<(src.owned - 1) / threads + 1, threads, 0, step.stream(p)>>>(
      src.owned,
      p,
      w.local,
      mesh,
      offsets[p],
      w.routes.data(),
      mean,
      src.charge,
      w.particles.data(),
      w.outgoing.data(),
      w.index.data());
    GPU_CHECK_KERNEL
  }
  pending_ = &step;
  exchange(step, false);
}

void PPPMMesh::prepare_faces(const FFTLayout& layout, int fields)
{
  if (layout_ && *layout_ == layout && fields == fields_)
    return;
  layout_.reset(new FFTLayout(layout));
  faces_.clear();
  int inbox[Partition::max_partitions] = {};
  const int nz = layout.extent(2);
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    if (!slab.count || slab.count == nz)
      continue;
    for (int slot = 0; slot < 4; ++slot) {
      const long long z =
        static_cast<long long>(slab.begin) + (slot < 2 ? 0 : slab.count) + slot - 2;
      const int global = (z + nz) % nz;
      const int owner = plane_owner(global, nz, layout.partitions());
      faces_.push_back({p, slot, owner, global - layout.input(owner).begin, inbox[owner]++});
    }
  }
  const size_t plane = static_cast<size_t>(layout.extent(0)) * layout.extent(1);
  for (int p = 0; p < layout.partitions(); ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    if (layout.input(p).count && !faces_.empty())
      reserve(w.halo, 4 * plane * fields);
    if (inbox[p])
      reserve(w.inbox, std::max(inbox[p], fields) * plane);
  }
}

void PPPMMesh::deposit(Partition::Step& step, DistributedFFT& fft)
{
  if (pending_ != &step || deposited_ || layout_->batch() != 1)
    PRINT_INPUT_ERROR("PPPM deposition requires a fresh single-field assignment.");
  const auto& layout = *layout_;
  fft.prepare(layout, step.is_emulated());
  const int nx = layout.extent(0), ny = layout.extent(1), nz = layout.extent(2);
  const size_t plane = static_cast<size_t>(nx) * ny;
  const size_t extra = faces_.empty() ? 0 : 4 * plane;
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    if (!slab.count)
      continue;
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    CHECK(gpuEventRecord(w.copied, fft.stream(p)));
    CHECK(gpuStreamWaitEvent(stream, w.copied, 0));
    const size_t size = std::max(slab.elements, extra);
    clear_charge_grid<<<(size - 1) / threads + 1, threads, 0, stream>>>(
      slab.elements, fft.grid(p), extra, w.halo.data());
    GPU_CHECK_KERNEL
    const int n = w.local + w.imported;
    if (n) {
      deposit_charge<<<(n - 1) / threads + 1, threads, 0, stream>>>(
        n, w.particles.data(), layout.axis(2), nx, ny, nz, slab, fft.grid(p), w.halo.data());
      GPU_CHECK_KERNEL
    }
  }

  exchange_faces(step, fft, false);
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, step.stream(p)));
    CHECK(gpuStreamWaitEvent(fft.stream(p), work_[p].copied, 0));
  }
  deposited_ = true;
  CHECK(gpuSetDevice(0));
}

void PPPMMesh::exchange_faces(Partition::Step& step, DistributedFFT& fft, bool reverse)
{
  const auto& layout = *layout_;
  const size_t plane = static_cast<size_t>(layout.extent(0)) * layout.extent(1);
  const size_t length = reverse ? fields_ * plane : plane;
  for (const auto& face : faces_) {
    auto& owner = work_[face.owner];
    auto& source = work_[face.source];
    const int from = reverse ? face.owner : face.source;
    const int to = reverse ? face.source : face.owner;
    const int src = step.device(from);
    const int dst = step.device(to);
    CHECK(gpuSetDevice(src));
    const auto stream = step.stream(from);
    float* boundary = source.halo.data() + face.slot * length;
    float* buffer = owner.inbox.data();
    if (reverse) {
      pack_plane<<<(plane - 1) / threads + 1, threads, 0, stream>>>(
        plane, layout.input(from).elements, fields_, fft.grid(from) + face.plane * plane, buffer);
      GPU_CHECK_KERNEL
    } else {
      buffer += face.inbox * plane;
    }
    const float* send = reverse ? buffer : boundary;
    float* receive = reverse ? boundary : buffer;
    const size_t bytes = length * sizeof(float);
    if (src == dst)
      CHECK(gpuMemcpyAsync(receive, send, bytes, gpuMemcpyDeviceToDevice, stream));
    else
      CHECK(gpuMemcpyPeerAsync(receive, dst, send, src, bytes, stream));
  }
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, step.stream(p)));
  }
  for (const auto& face : faces_) {
    const int from = reverse ? face.owner : face.source;
    const int to = reverse ? face.source : face.owner;
    CHECK(gpuSetDevice(step.device(to)));
    const auto stream = step.stream(to);
    CHECK(gpuStreamWaitEvent(stream, work_[from].copied, 0));
    if (!reverse) {
      add_plane<<<(plane - 1) / threads + 1, threads, 0, stream>>>(
        plane, work_[to].inbox.data() + face.inbox * plane, fft.grid(to) + face.plane * plane);
      GPU_CHECK_KERNEL
    }
  }
}

void PPPMMesh::read_fields(Partition::Step& step, DistributedFFT& fft, GPU_Vector<float>** result)
{
  if (pending_ != &step || !deposited_ || (fields_ != 4 && fields_ != 10))
    PRINT_INPUT_ERROR("PPPM interpolation requires deposition and four or ten fields.");
  const auto& layout = *layout_;
  int mesh[3];
  for (int d = 0; d < 3; ++d)
    mesh[layout.axis(d)] = layout.extent(d);
  const int count = layout.partitions();
  const int axis = layout.axis(2);
  if (!fft.matches(FFTLayout(mesh, axis, count, fields_), step.is_emulated()))
    PRINT_INPUT_ERROR("PPPM inverse FFT layout does not match the assigned mesh.");
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    CHECK(gpuEventRecord(work_[p].copied, fft.stream(p)));
    CHECK(gpuStreamWaitEvent(step.stream(p), work_[p].copied, 0));
  }
  exchange_faces(step, fft, true);
  const int nx = layout.extent(0), ny = layout.extent(1), nz = layout.extent(2);
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(step.device(p)));
    auto& w = work_[p];
    const auto stream = step.stream(p);
    const int n = w.local + w.imported;
    if (n) {
      const int blocks = (n - 1) / threads + 1;
      float* out = result[p] ? result[p]->data() : nullptr;
      if (fields_ == 4)
        interpolate_fields<4><<<blocks, threads, 0, stream>>>(
          tasks(p), axis, nx, ny, nz, layout.input(p), fft.grid(p), w.halo.data(), out);
      else
        interpolate_fields<10><<<blocks, threads, 0, stream>>>(
          tasks(p), axis, nx, ny, nz, layout.input(p), fft.grid(p), w.halo.data(), out);
      GPU_CHECK_KERNEL
    }
    CHECK(gpuEventRecord(w.copied, stream));
    CHECK(gpuStreamWaitEvent(fft.stream(p), w.copied, 0));
  }
  CHECK(gpuSetDevice(0));
}

PPPMMesh::Tasks PPPMMesh::tasks(int p)
{
  if (!pending_ || p < 0 || p >= static_cast<int>(work_.size()))
    PRINT_INPUT_ERROR("No active PPPM tasks for this partition.");
  auto& w = work_[p];
  return {w.local, w.imported, w.particles.data(), w.index.data(), w.replies.data()};
}

void PPPMMesh::exchange(Partition::Step& step, bool reverse)
{
  if (pending_ != &step)
    PRINT_INPUT_ERROR("No matching PPPM mesh assignment.");
  for (const auto& t : transfers_) {
    auto& a = work_[t.source];
    auto& b = work_[t.target];
    const int from = reverse ? t.target : t.source;
    const int to = reverse ? t.source : t.target;
    const auto stream = step.stream(from);
    const int src = step.device(from);
    const int dst = step.device(to);
    CHECK(gpuSetDevice(src));
    const void* input;
    void* output;
    size_t bytes;
    if (reverse) {
      input = b.replies.data() + static_cast<size_t>(t.receive_offset) * fields_;
      output = a.returned.data() + static_cast<size_t>(t.send_offset) * fields_;
      bytes = static_cast<size_t>(t.count) * fields_ * sizeof(float);
    } else {
      input = a.outgoing.data() + t.send_offset;
      output = b.particles.data() + b.local + t.receive_offset;
      bytes = static_cast<size_t>(t.count) * sizeof(Particle);
    }
    if (src == dst)
      CHECK(gpuMemcpyAsync(output, input, bytes, gpuMemcpyDeviceToDevice, stream));
    else
      CHECK(gpuMemcpyPeerAsync(output, dst, input, src, bytes, stream));
  }
  for (int p = 0; p < step.num_partitions(); ++p) {
    auto& w = work_[p];
    if (reverse ? w.imported : w.sent) {
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventRecord(w.copied, step.stream(p)));
    }
  }
  for (const auto& t : transfers_) {
    const int from = reverse ? t.target : t.source;
    const int to = reverse ? t.source : t.target;
    CHECK(gpuSetDevice(step.device(to)));
    CHECK(gpuStreamWaitEvent(step.stream(to), work_[from].copied, 0));
  }
  CHECK(gpuSetDevice(0));
}

void PPPMMesh::scatter(int p, gpuStream_t stream, GPU_Vector<float>& field)
{
  const auto& w = work_[p];
  if (!w.sent)
    return;
  if (
    field.device_id() != w.device || field.size() / fields_ < static_cast<size_t>(w.local + w.sent))
    PRINT_INPUT_ERROR("Invalid PPPM return buffer.");
  scatter_fields<<<(w.sent - 1) / threads + 1, threads, 0, stream>>>(
    w.sent, fields_, w.index.data() + w.local, w.returned.data(), field.data());
  GPU_CHECK_KERNEL
}
