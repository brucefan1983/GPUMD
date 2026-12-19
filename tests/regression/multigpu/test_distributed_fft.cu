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

// Zheyong Fan: compare distributed FFTs against a single-device three-dimensional transform.

#include "force/partition/distributed_fft.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#ifdef NDEBUG
#error "Run the distributed FFT checks with assertions enabled."
#endif

namespace
{
using Field = std::vector<gpufftComplex>;

void reference(const int mesh[3], const Field& input, Field& spectrum, Field& inverse)
{
  CHECK(gpuSetDevice(0));
  const int n = mesh[0] * mesh[1] * mesh[2];
  GPU_Vector<gpufftComplex> field(n);
  gpufftHandle plan;
  assert(gpufftPlan3d(&plan, mesh[2], mesh[1], mesh[0], GPUFFT_C2C) == GPUFFT_SUCCESS);
  for (size_t offset = 0; offset < input.size(); offset += n) {
    field.copy_from_host(input.data() + offset);
    assert(gpufftExecC2C(plan, field.data(), field.data(), GPUFFT_FORWARD) == GPUFFT_SUCCESS);
    field.copy_to_host(spectrum.data() + offset);
    assert(gpufftExecC2C(plan, field.data(), field.data(), GPUFFT_INVERSE) == GPUFFT_SUCCESS);
    field.copy_to_host(inverse.data() + offset);
  }
  assert(gpufftDestroy(plan) == GPUFFT_SUCCESS);
}

void transfer(
  DistributedFFT& fft,
  const int mesh[3],
  int direction,
  int count,
  int batch,
  bool spectral,
  bool upload,
  Field& global)
{
  const int axes[3][3] = {{1, 2, 0}, {2, 0, 1}, {0, 1, 2}};
  const int fast = axes[direction][spectral ? 2 : 0];
  const int middle = axes[direction][spectral ? 0 : 1];
  const int slow = axes[direction][spectral ? 1 : 2];
  size_t total = 0;
  for (int p = 0; p < count; ++p) {
    CHECK(gpuSetDevice(fft.device(p)));
    const int begin = p * mesh[slow] / count;
    const int end = (p + 1) * mesh[slow] / count;
    gpufftComplex* data = spectral ? fft.spectrum(p) : fft.grid(p);
    if (begin == end) {
      assert(!data);
      continue;
    }
    Field local(batch * (end - begin) * mesh[middle] * mesh[fast]);
    const size_t bytes = local.size() * sizeof(gpufftComplex);
    if (!upload)
      CHECK(gpuMemcpy(local.data(), data, bytes, gpuMemcpyDeviceToHost));
    size_t index = 0;
    for (int f = 0; f < batch; ++f) {
      for (int k = begin; k < end; ++k) {
        for (int j = 0; j < mesh[middle]; ++j) {
          for (int i = 0; i < mesh[fast]; ++i) {
            int pos[3];
            pos[fast] = i;
            pos[middle] = j;
            pos[slow] = k;
            const int g = pos[0] + mesh[0] * (pos[1] + mesh[1] * (pos[2] + mesh[2] * f));
            if (upload)
              local[index] = global[g];
            else
              global[g] = local[index];
            ++index;
          }
        }
      }
    }
    if (upload)
      CHECK(gpuMemcpy(data, local.data(), bytes, gpuMemcpyHostToDevice));
    total += index;
  }
  assert(total == global.size());
}

double error(gpufftComplex a, gpufftComplex b)
{
  const double diff = std::hypot(double(a.x) - b.x, double(a.y) - b.y);
  assert(std::isfinite(diff));
  return diff;
}

void check(DistributedFFT& fft, const int mesh[3], int axis, int count, int batch, bool emulate)
{
  const int n = mesh[0] * mesh[1] * mesh[2];
  Field input(batch * n), expected(input.size()), restored(input.size()), result(input.size());
  std::mt19937 rng(12345);
  for (auto& value : input) {
    value.x = (int(rng() % 1024) - 512) / 512.0f;
    value.y = (int(rng() % 1024) - 512) / 512.0f;
  }
  reference(mesh, input, expected, restored);
  const FFTLayout layout(mesh, axis, count, batch);
  const int previous = emulate ? 0 : count - 1;
  CHECK(gpuSetDevice(previous));
  assert(fft.prepare(layout, emulate));
  int device;
  CHECK(gpuGetDevice(&device));
  assert(device == previous);
  transfer(fft, mesh, axis, count, batch, false, true, input);
  fft.forward();
  fft.synchronize();
  CHECK(gpuGetDevice(&device));
  assert(device == previous);
  transfer(fft, mesh, axis, count, batch, true, false, result);

  double forward = 0, dc = 0;
  for (int f = 0; f < batch; ++f) {
    gpufftComplex sum{0.0f, 0.0f};
    for (int i = f * n; i < (f + 1) * n; ++i) {
      forward = std::max(forward, error(result[i], expected[i]));
      sum.x += input[i].x;
      sum.y += input[i].y;
    }
    dc = std::max(dc, error(result[f * n], sum));
  }
  forward /= std::sqrt(double(n));
  dc /= std::sqrt(double(n));

  assert(!fft.prepare(layout, emulate));
  fft.inverse();
  fft.synchronize();
  CHECK(gpuGetDevice(&device));
  assert(device == previous);
  transfer(fft, mesh, axis, count, batch, false, false, result);
  double inverse = 0, roundtrip = 0;
  for (size_t i = 0; i < input.size(); ++i) {
    inverse = std::max(inverse, error(result[i], restored[i]) / n);
    const gpufftComplex scaled{result[i].x / n, result[i].y / n};
    roundtrip = std::max(roundtrip, error(scaled, input[i]));
  }
  const bool ok = std::max({forward, dc, inverse, roundtrip}) < 1.0e-5;
  std::printf(
    "FFT %s P=%d axis=%c fields=%d spectrum=%.3g DC=%.3g inverse=%.3g roundtrip=%.3g %s\n",
    emulate ? "logical" : "physical",
    count,
    "xyz"[axis],
    batch,
    forward,
    dc,
    inverse,
    roundtrip,
    ok ? "PASS" : "FAIL");
  if (!ok)
    std::exit(1);
}
} // namespace

int main()
{
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  assert(devices > 0);
  const int mesh[3] = {20, 18, 28};
  const int sparse[3] = {5, 3, 2};
  {
    DistributedFFT fft;
    check(fft, mesh, 2, 2, 1, true);
    check(fft, mesh, 0, 3, 4, true);
    check(fft, mesh, 1, 4, 10, true);
    check(fft, sparse, 2, 4, 1, true);
    if (devices >= 2)
      check(fft, mesh, 2, 2, 4, false);
  }
  int device;
  CHECK(gpuGetDevice(&device));
  assert(device == (devices >= 2 ? 1 : 0));
  CHECK(gpuSetDevice(0));
  std::puts("Distributed 3D FFT: PASS");
}
