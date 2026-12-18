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
// Zheyong Fan: distributed FFT transpose checks.

#include "force/partition/distributed_fft.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>

#ifdef NDEBUG
#error "Run the FFT transpose checks with assertions enabled."
#endif

namespace
{
using HostFields = std::vector<std::vector<gpufftComplex>>;

void check_device(int expected)
{
  int device;
  CHECK(gpuGetDevice(&device));
  assert(device == expected);
}

void check_values(GPU_Vector<gpufftComplex>& data, const std::vector<gpufftComplex>& expected)
{
  assert(data.size() == expected.size());
  std::vector<gpufftComplex> host(data.size());
  data.copy_to_host(host.data());
  for (size_t i = 0; i < host.size(); ++i) {
    if (expected[i].x != host[i].x || expected[i].y != host[i].y) {
      std::fprintf(
        stderr,
        "FFT transpose mismatch at %zu: (%g,%g) expected (%g,%g)\n",
        i,
        host[i].x,
        host[i].y,
        expected[i].x,
        expected[i].y);
      std::exit(1);
    }
  }
}

void check(FFTTranspose& plan, const int mesh[3], int direction, int count, int batch, bool emulate)
{
  const int axes[3][3] = {{1, 2, 0}, {2, 0, 1}, {0, 1, 2}};
  const int x = axes[direction][0], y = axes[direction][1], z = axes[direction][2];
  const int nx = mesh[x], ny = mesh[y], nz = mesh[z];
  const FFTLayout layout(mesh, direction, count, batch);
  const int original = emulate ? 0 : count - 1;
  CHECK(gpuSetDevice(original));
  assert(plan.prepare(layout, emulate));
  assert(!plan.prepare(layout, emulate));
  check_device(original);
  for (int d = 0; d < 3; ++d)
    assert(layout.axis(d) == axes[direction][d]);

  FFTTranspose::Fields input(count), transposed(count), restored(count);
  HostFields a(count), b(count);
  for (int p = 0; p < count; ++p) {
    const int z0 = p * nz / count, z1 = (p + 1) * nz / count;
    const int y0 = p * ny / count, y1 = (p + 1) * ny / count;
    const auto in = layout.input(p);
    const auto out = layout.output(p);
    assert(in.begin == z0 && in.count == z1 - z0);
    assert(out.begin == y0 && out.count == y1 - y0);
    assert(in.elements == static_cast<size_t>(batch) * (z1 - z0) * ny * nx);
    assert(out.elements == static_cast<size_t>(batch) * (y1 - y0) * nx * nz);
    size_t sent = 0, received = 0;
    for (int q = 0; q < count; ++q) {
      sent += layout.exchange_size(p, q);
      received += layout.exchange_size(q, p);
    }
    assert(sent == in.elements && received == out.elements);
    assert(plan.device(p) == (emulate ? 0 : p));
    CHECK(gpuSetDevice(plan.device(p)));
    input[p].resize(in.elements);
    transposed[p].resize(out.elements);
    restored[p].resize(in.elements);
    a[p].resize(in.elements);
    b[p].resize(out.elements);
  }

  for (int pass = 0; pass < 2; ++pass) {
    for (int f = 0; f < batch; ++f) {
      for (int k = 0; k < mesh[2]; ++k) {
        for (int j = 0; j < mesh[1]; ++j) {
          for (int i = 0; i < mesh[0]; ++i) {
            const int pos[3] = {i, j, k};
            const int p = ((pos[z] + 1) * count - 1) / nz;
            const int q = ((pos[y] + 1) * count - 1) / ny;
            const int z0 = p * nz / count, z1 = (p + 1) * nz / count;
            const int y0 = q * ny / count, y1 = (q + 1) * ny / count;
            gpufftComplex label;
            label.x = 1 + i + mesh[0] * (j + mesh[1] * (k + mesh[2] * (f + batch * pass)));
            label.y = -label.x - .5f;
            a[p][((f * (z1 - z0) + pos[z] - z0) * ny + pos[y]) * nx + pos[x]] = label;
            b[q][((f * (y1 - y0) + pos[y] - y0) * nx + pos[x]) * nz + pos[z]] = label;
          }
        }
      }
    }
    for (int p = 0; p < count; ++p) {
      CHECK(gpuSetDevice(plan.device(p)));
      input[p].copy_from_host(a[p].data());
    }
    CHECK(gpuSetDevice(original));
    plan.forward(input, transposed);
    check_device(original);
    plan.inverse(transposed, restored);
    check_device(original);
    plan.synchronize();
    check_device(original);
    for (int p = 0; p < count; ++p) {
      CHECK(gpuSetDevice(plan.device(p)));
      check_values(transposed[p], b[p]);
      check_values(restored[p], a[p]);
    }
  }
  std::printf(
    "FFT transpose %s P=%d axis=%c mesh=%dx%dx%d fields=%d PASS\n",
    emulate ? "logical" : "physical",
    count,
    "xyz"[direction],
    mesh[0],
    mesh[1],
    mesh[2],
    batch);
}
} // namespace

int main()
{
  const int large[3] = {2048, 1024, 1024};
  const FFTLayout layout(large, 2, 2, 10);
  assert(layout.exchange_size(0, 1) == 10ULL * 512 * 512 * 2048);
  assert(layout.input(1).elements == 10ULL * 512 * 1024 * 2048);

  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  assert(devices > 0);
  const int mesh[3] = {37, 41, 101};
  const int sparse[3] = {5, 2, 3};
  {
    FFTTranspose plan;
    check(plan, mesh, 2, 1, 1, true);
    check(plan, mesh, 2, 2, 1, true);
    check(plan, mesh, 0, 3, 4, true);
    check(plan, mesh, 1, 4, 10, true);
    check(plan, sparse, 2, 4, 1, true);
    if (devices >= 2)
      check(plan, mesh, 2, 2, 4, false);
  }
  check_device(devices >= 2 ? 1 : 0);
  CHECK(gpuSetDevice(0));
  std::puts("FFT slab layout and exact transpose: PASS");
}
