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
#include "force/partition/exchange.cuh"
#include "pppm_mesh.cuh"
#include "pppm_weights.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
constexpr int threads = 128;

int plane_owner(int center, int size, int partitions)
{
  return ((static_cast<long long>(center) + 1) * partitions - 1) / size;
}

struct Position {
  float s[3];
};

struct Halo {
  int left, right;
  int size() const { return left + right; }
};

struct Mesh {
  int k[3];
};

__global__ void prepare_positions(
  int owned,
  size_t stride,
  const double* position,
  const float* charge,
  Box box,
  Mesh mesh,
  Position* scaled,
  double* total)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = threadIdx.x;
  float q = 0.0f;
  if (i < owned) {
    const double x = position[i];
    const double y = position[i + stride];
    const double z = position[i + 2 * stride];
    for (int d = 0; d < 3; ++d) {
      const double* h = box.cpu_h + 9 + 3 * d;
      double f = h[0] * x + h[1] * y + h[2] * z;
      if (f < 0.0 || f >= 1.0)
        f -= floor(f);
      if (!isfinite(f))
        gpuTrap();
      scaled[i].s[d] = static_cast<float>(f * mesh.k[d]);
    }
    q = charge[i];
    if (!isfinite(q))
      gpuTrap();
  }
  if (total) {
    __shared__ double sum[threads];
    sum[t] = q;
    __syncthreads();
    for (int offset = threads / 2; offset; offset /= 2) {
      if (t < offset)
        sum[t] += sum[t + offset];
      __syncthreads();
    }
    if (t == 0)
      atomicAdd(total, sum[0]);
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
    z = wrap_index(iz - begin, nz);
  }

  __device__ int layer(int k, int nz, int count, Halo halo, bool& local) const
  {
    const int index = wrap_index(z + k - 2, nz);
    local = index < count;
    if (local)
      return index;
    if (index >= nz - halo.left)
      return index - (nz - halo.left);
    if (index >= count + halo.right)
      gpuTrap();
    return halo.left + index - count;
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
  const Position* scaled,
  float* charge,
  const double* total,
  int num_atoms,
  Halo layers,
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
  float q = charge[i];
  if (total) {
    q -= static_cast<float>(*total / num_atoms);
    charge[i] = q;
  }
  const Stencil stencil(scaled[i].s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  for (int k = 0; k < 5; ++k) {
    bool local;
    const size_t base = stencil.layer(k, nz, slab.count, layers, local) * plane;
    for (int j = 0; j < 5; ++j) {
      const size_t row = base + static_cast<size_t>(stencil.y[j]) * nx;
      for (int m = 0; m < 5; ++m) {
        const size_t index = row + stencil.x[m];
        const float weight = stencil.wx[m] * stencil.wy[j] * stencil.wz[k];
        float* dest = local ? &grid[index].x : halo + index;
        atomicAdd(dest, q * weight);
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

__global__ void pack_planes(
  size_t size, size_t plane, size_t stride, int fields, const gpufftComplex* grid, float* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    const size_t offset = i + (i / plane) * (fields - 1) * plane;
    for (int f = 0; f < fields; ++f)
      buffer[offset + f * plane] = grid[f * stride + i].x;
  }
}

template <int fields>
__global__ void interpolate_fields(
  int n,
  const Position* scaled,
  Halo layers,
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
  if (i >= n)
    return;
  const Stencil stencil(scaled[i].s, axis, nx, ny, nz, slab.begin);
  const size_t plane = static_cast<size_t>(nx) * ny;
  float values[fields] = {};
  for (int k = 0; k < 5; ++k) {
    bool local;
    const int layer = stencil.layer(k, nz, slab.count, layers, local);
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
  for (int f = 0; f < fields; ++f)
    result[static_cast<size_t>(i) * fields + f] = values[f];
}

Halo required_halo(const Partition::Step& step, const FFTLayout& layout, int p)
{
  if (!step.layout(p).num_owned())
    return {};
  const auto slab = layout.input(p);
  const int nz = layout.extent(2);
  double lo, hi;
  step.fractional_bounds(p, layout.axis(2), lo, hi);
  const double eps = 2.0 * std::numeric_limits<float>::epsilon();
  const int first = static_cast<int>(std::floor((std::max(-1.0, lo) - eps) * nz + 0.5)) - 2;
  const int end = static_cast<int>(std::floor((std::min(2.0, hi) + eps) * nz + 0.5)) + 3;
  const int remote = nz - slab.count;
  const int left = std::min(remote, std::max(0, slab.begin - first));
  const int right = std::min(remote - left, std::max(0, end - slab.begin - slab.count));
  return {left, right};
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
  Halo layers{};
  int owned = 0;
  float* charge = nullptr;
  GPU_Vector<Position> scaled;
  GPU_Vector<double> total;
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
  }
  work_.clear();
  reduction_.reset();
  layout_.reset();
  faces_.clear();
  CHECK(gpuSetDevice(previous));
}

void PPPMMesh::prepare(
  Partition::Step& step,
  const FFTLayout& layout,
  const Box& box,
  int fields,
  const Input* input,
  bool neutralize)
{
  const int count = step.num_partitions();
  if (
    pending_ || count != layout.partitions() || layout.batch() != 1 ||
    (fields != 4 && fields != 10))
    PRINT_INPUT_ERROR("Invalid PPPM mesh layout, field count or unfinished exchange.");
  if (static_cast<int>(work_.size()) != count || work_.back().device != step.device(count - 1)) {
    clear();
    work_.resize(count);
    for (int p = 0; p < count; ++p) {
      auto& w = work_[p];
      w.device = step.device(p);
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventCreateWithFlags(&w.copied, gpuEventDisableTiming));
    }
  }
  prepare_faces(step, layout, fields);
  fields_ = fields;
  deposited_ = false;
  neutralize_ = neutralize;
  Mesh mesh{};
  for (int d = 0; d < 3; ++d)
    mesh.k[layout.axis(d)] = layout.extent(d);
  double* totals[Partition::max_partitions]{};
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    const auto& src = input[p];
    w.owned = src.owned;
    w.charge = src.charge;
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    if (neutralize) {
      reserve(w.total, 1);
      w.total.fill_async(0.0, stream);
      totals[p] = w.total.data();
    }
    if (!src.owned)
      continue;
    reserve(w.scaled, src.owned);
    prepare_positions<<<(src.owned - 1) / threads + 1, threads, 0, stream>>>(
      src.owned, src.stride, src.position, src.charge, box, mesh, w.scaled.data(), totals[p]);
    GPU_CHECK_KERNEL
  }
  if (neutralize) {
    if (!reduction_)
      reduction_ = std::make_unique<PartitionExchange<double>>();
    reduction_->prepare_sum(count, step);
    reduction_->sum(totals, 0, 1);
  }
  pending_ = &step;
  CHECK(gpuSetDevice(0));
}

void PPPMMesh::prepare_faces(const Partition::Step& step, const FFTLayout& layout, int fields)
{
  bool changed = !layout_ || !(*layout_ == layout) || fields_ != fields;
  for (int p = 0; p < layout.partitions(); ++p) {
    const Halo h = required_halo(step, layout, p);
    auto& previous = work_[p].layers;
    if (previous.left != h.left || previous.right != h.right)
      changed = true;
    previous = h;
  }
  if (!changed)
    return;
  layout_.reset(new FFTLayout(layout));
  faces_.clear();
  const int nz = layout.extent(2);
  const size_t plane = static_cast<size_t>(layout.extent(0)) * layout.extent(1);
  int inbox[Partition::max_partitions]{};
  int send[Partition::max_partitions]{};
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    const auto h = work_[p].layers;
    for (int slot = 0; slot < h.size();) {
      const bool left = slot < h.left;
      const int remaining = (left ? h.left : h.size()) - slot;
      const int global = (slab.begin + (left ? 0 : slab.count) + slot - h.left + nz) % nz;
      const int owner = plane_owner(global, nz, layout.partitions());
      const auto target = layout.input(owner);
      const int first = global - target.begin;
      const int count = std::min(remaining, target.count - first);
      faces_.push_back({p, slot, owner, first, count, inbox[owner]});
      inbox[owner] += count;
      send[owner] = std::max(send[owner], count);
      slot += count;
    }
  }
  for (int p = 0; p < layout.partitions(); ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    reserve(w.halo, w.layers.size() * plane * fields);
    reserve(w.inbox, std::max(inbox[p], send[p] * fields) * plane);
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
  for (int p = 0; p < layout.partitions(); ++p) {
    const auto slab = layout.input(p);
    auto& w = work_[p];
    const size_t extra = w.layers.size() * plane;
    if (!slab.count && !extra)
      continue;
    CHECK(gpuSetDevice(w.device));
    const auto stream = step.stream(p);
    CHECK(gpuEventRecord(w.copied, fft.stream(p)));
    CHECK(gpuStreamWaitEvent(stream, w.copied, 0));
    CHECK(gpuEventRecord(w.copied, stream));
    const size_t size = std::max(slab.elements, extra);
    clear_charge_grid<<<(size - 1) / threads + 1, threads, 0, stream>>>(
      slab.elements, fft.grid(p), extra, w.halo.data());
    GPU_CHECK_KERNEL
    const int n = w.owned;
    if (n) {
      deposit_charge<<<(n - 1) / threads + 1, threads, 0, stream>>>(
        n,
        w.scaled.data(),
        w.charge,
        neutralize_ ? w.total.data() : nullptr,
        step.num_atoms(),
        w.layers,
        layout.axis(2),
        nx,
        ny,
        nz,
        slab,
        fft.grid(p),
        w.halo.data());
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
  if (faces_.empty())
    return;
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
      const size_t size = face.count * plane;
      pack_planes<<<(size - 1) / threads + 1, threads, 0, stream>>>(
        size,
        plane,
        layout.input(from).elements,
        fields_,
        fft.grid(from) + face.plane * plane,
        buffer);
      GPU_CHECK_KERNEL
    } else {
      CHECK(gpuStreamWaitEvent(stream, owner.copied, 0));
      buffer += face.inbox * plane;
    }
    const float* send = reverse ? buffer : boundary;
    float* receive = reverse ? boundary : buffer;
    const size_t bytes = face.count * length * sizeof(float);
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
      const size_t size = face.count * plane;
      add_plane<<<(size - 1) / threads + 1, threads, 0, stream>>>(
        size, work_[to].inbox.data() + face.inbox * plane, fft.grid(to) + face.plane * plane);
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
    const int n = w.owned;
    if (n) {
      const int blocks = (n - 1) / threads + 1;
      if (fields_ == 4)
        interpolate_fields<4><<<blocks, threads, 0, stream>>>(
          n,
          w.scaled.data(),
          w.layers,
          axis,
          nx,
          ny,
          nz,
          layout.input(p),
          fft.grid(p),
          w.halo.data(),
          result[p]->data());
      else
        interpolate_fields<10><<<blocks, threads, 0, stream>>>(
          n,
          w.scaled.data(),
          w.layers,
          axis,
          nx,
          ny,
          nz,
          layout.input(p),
          fft.grid(p),
          w.halo.data(),
          result[p]->data());
      GPU_CHECK_KERNEL
    }
    CHECK(gpuEventRecord(w.copied, stream));
    CHECK(gpuStreamWaitEvent(fft.stream(p), w.copied, 0));
  }
  CHECK(gpuSetDevice(0));
}
