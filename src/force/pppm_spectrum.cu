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
#include "pppm_influence.cuh"
#include "pppm_spectrum.cuh"
#include "utilities/error.cuh"
#include <algorithm>

namespace
{
constexpr int threads = 128;
constexpr int components = 7;

__device__ void reduce_block(const double* sums, double* output)
{
  __shared__ double buffer[components][threads];
  const int t = threadIdx.x;
#pragma unroll
  for (int d = 0; d < components; ++d)
    buffer[d][t] = sums[d];
  for (int offset = threads / 2; offset; offset /= 2) {
    __syncthreads();
    if (t < offset) {
#pragma unroll
      for (int d = 0; d < components; ++d)
        buffer[d][t] += buffer[d][t + offset];
    }
  }
  if (t == 0) {
    for (int d = 0; d < components; ++d)
      output[d * gridDim.x + blockIdx.x] = buffer[d][0];
  }
}

__global__ void finish_sums(int blocks, const double* partial, double* output)
{
  double sums[components] = {};
  for (int i = threadIdx.x; i < blocks; i += threads) {
    for (int d = 0; d < components; ++d)
      sums[d] += partial[d * blocks + i];
  }
  reduce_block(sums, output);
}

__device__ inline PPPMMode
slab_mode(const PPPM::Para& para, int i, int axis, int na, int nc, int begin, DispersionMode* mode)
{
  const int c = i % nc;
  const int a = (i / nc) % na;
  const int b = begin + i / (nc * na);
  return axis == 0 ? pppm_mode(para, c, a, b, mode)
                   : (axis == 1 ? pppm_mode(para, b, c, a, mode) : pppm_mode(para, a, b, c, mode));
}

__global__ void cache_dispersion(
  PPPM::Para para, int axis, int na, int nc, int begin, int count, DispersionMode* modes)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    DispersionMode m;
    slab_mode(para, i, axis, na, nc, begin, &m);
    modes[i] = m;
  }
}

bool same_mesh(const PPPM::Para& a, const PPPM::Para& b)
{
  if (a.alpha != b.alpha || a.alpha_factor != b.alpha_factor || a.two_pi_over_V != b.two_pi_over_V)
    return false;
  for (int d = 0; d < 3; ++d)
    if (a.K[d] != b.K[d] || !std::equal(a.b[d], a.b[d] + 3, b.b[d]))
      return false;
  return true;
}

template <int fields>
__global__ void solve(
  PPPM::Para para,
  int axis,
  int na,
  int nc,
  int begin,
  int count,
  const DispersionMode* modes,
  const gpufftComplex* charge,
  gpufftComplex* output,
  double* partial)
{
  double sums[components] = {};
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    PPPMMode m;
    float h;
    if (modes) {
      const auto v = modes[i];
      m = {v.kx, v.ky, v.kz, 0.0f, v.G};
      h = v.H;
    } else {
      m = slab_mode(para, i, axis, na, nc, begin, nullptr);
      if (m.ksq == 0.0f) {
        for (int f = 0; f < fields; ++f)
          output[f * count + i] = {0.0f, 0.0f};
        continue;
      }
      h = 2.0f * para.alpha_factor + 2.0f / m.ksq;
    }
    const auto s = charge[i];
    const gpufftComplex phi = {m.G * s.x, m.G * s.y};
    output[i] = phi;
    output[count + i] = {s.y * m.kx * m.G, -s.x * m.kx * m.G};
    output[2 * count + i] = {s.y * m.ky * m.G, -s.x * m.ky * m.G};
    output[3 * count + i] = {s.y * m.kz * m.G, -s.x * m.kz * m.G};

    const float diagonal = modes ? m.G : 1.0f;
    const float tensor[6] = {
      diagonal - h * m.kx * m.kx,
      diagonal - h * m.ky * m.ky,
      diagonal - h * m.kz * m.kz,
      -h * m.kx * m.ky,
      -h * m.ky * m.kz,
      -h * m.kz * m.kx};
    if (fields == 4) {
      const float power = s.x * s.x + s.y * s.y;
      const float energy = m.G * power;
      sums[0] += energy;
#pragma unroll
      for (int d = 0; d < 6; ++d)
        sums[1 + d] += (modes ? power : energy) * tensor[d];
    } else {
      const auto source = modes ? s : phi;
#pragma unroll
      for (int d = 0; d < 6; ++d)
        output[(4 + d) * count + i] = {tensor[d] * source.x, tensor[d] * source.y};
    }
  }
  if (fields == 4)
    reduce_block(sums, partial);
}
} // namespace

struct PPPMSpectrum::Workspace {
  int device;
  gpuEvent_t ready, done;
  GPU_Vector<DispersionMode> modes;
  GPU_Vector<double> partial, result;
};

PPPMSpectrum::PPPMSpectrum() = default;
PPPMSpectrum::~PPPMSpectrum() { clear(); }

void PPPMSpectrum::clear()
{
  if (work_.empty())
    return;
  int previous;
  CHECK(gpuGetDevice(&previous));
  for (auto& w : work_) {
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventSynchronize(w.done));
    CHECK(gpuEventDestroy(w.ready));
    CHECK(gpuEventDestroy(w.done));
  }
  reduction_.reset();
  work_.clear();
  cached_axis_ = -1;
  CHECK(gpuSetDevice(previous));
}

void PPPMSpectrum::compute(
  const PPPM::Para& para,
  const FFTLayout& field_layout,
  bool emulate,
  DistributedFFT& charge,
  DistributedFFT& fields,
  PPPMChannel channel)
{
  const int axis = field_layout.axis(2);
  const int count = field_layout.partitions();
  const int batch = field_layout.batch();
  if (
    &charge == &fields || (batch != 4 && batch != 10) ||
    !(field_layout == FFTLayout(para.K, axis, count, batch)) ||
    !charge.matches(FFTLayout(para.K, axis, count, 1), emulate))
    PRINT_INPUT_ERROR("Incompatible PPPM charge or field spectrum layout.");
  fields.prepare(field_layout, emulate);
  int previous;
  CHECK(gpuGetDevice(&previous));
  if (static_cast<int>(work_.size()) != count || work_.back().device != charge.device(count - 1)) {
    clear();
    work_.resize(count);
    for (int p = 0; p < count; ++p) {
      auto& w = work_[p];
      w.device = charge.device(p);
      CHECK(gpuSetDevice(w.device));
      CHECK(gpuEventCreateWithFlags(&w.ready, gpuEventDisableTiming));
      CHECK(gpuEventCreateWithFlags(&w.done, gpuEventDisableTiming));
    }
  }

  const bool dispersion = channel == PPPMChannel::Dispersion;
  const bool refresh = dispersion && (cached_axis_ != axis || !same_mesh(para, cached_));
  if (refresh) {
    cached_ = para;
    cached_axis_ = axis;
  }
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    const auto stream = fields.stream(p);
    const auto slab = field_layout.output(p);
    const int n = static_cast<int>(slab.elements / batch);
    const int blocks = std::min(1024, (n + threads - 1) / threads);
    const int na = field_layout.extent(0);
    const int nc = field_layout.extent(2);
    CHECK(gpuEventRecord(w.ready, charge.stream(p)));
    CHECK(gpuStreamWaitEvent(stream, w.ready, 0));
    if (refresh && blocks) {
      if (w.modes.size() < static_cast<size_t>(n))
        w.modes.resize(n);
      cache_dispersion<<<blocks, threads, 0, stream>>>(
        para, axis, na, nc, slab.begin, n, w.modes.data());
      GPU_CHECK_KERNEL
    }
    const auto* modes = dispersion ? w.modes.data() : nullptr;
    if (batch == 4) {
      if (!w.result.size())
        w.result.resize(components);
      const size_t size = static_cast<size_t>(blocks) * components;
      if (w.partial.size() < size)
        w.partial.resize(size);
      if (blocks) {
        solve<4><<<blocks, threads, 0, stream>>>(
          para,
          axis,
          na,
          nc,
          slab.begin,
          n,
          modes,
          charge.spectrum(p),
          fields.spectrum(p),
          w.partial.data());
        GPU_CHECK_KERNEL
      }
      finish_sums<<<1, threads, 0, stream>>>(blocks, w.partial.data(), w.result.data());
      GPU_CHECK_KERNEL
    } else if (blocks) {
      solve<10><<<blocks, threads, 0, stream>>>(
        para, axis, na, nc, slab.begin, n, modes, charge.spectrum(p), fields.spectrum(p), nullptr);
      GPU_CHECK_KERNEL
    }
  }
  if (batch == 4) {
    if (!reduction_)
      reduction_ = std::make_unique<PartitionExchange<double>>();
    reduction_->prepare_sum(count, fields);
    double* results[Partition::max_partitions];
    for (int p = 0; p < count; ++p)
      results[p] = work_[p].result.data();
    reduction_->sum(results, 0, components);
  }
  for (int p = 0; p < count; ++p) {
    auto& w = work_[p];
    CHECK(gpuSetDevice(w.device));
    CHECK(gpuEventRecord(w.done, fields.stream(p)));
    CHECK(gpuStreamWaitEvent(charge.stream(p), w.done, 0));
  }
  CHECK(gpuSetDevice(previous));
}

const double* PPPMSpectrum::totals(int p) const { return work_[p].result.data(); }
