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

// Zheyong Fan: PPPM deposition, field interpolation and adjoint check.

#include "force/pppm_partition.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#ifdef NDEBUG
#error "Run the PPPM mesh checks with assertions enabled."
#endif

namespace
{
constexpr int n = 257;
constexpr float sentinel = -8192.0f;

__global__ void set_charges(int owned, const int* id, float* charge)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < owned)
    charge[i] = id[i] + 1;
}

__host__ __device__ float sample(unsigned int g, int d)
{
  unsigned int code = g * 2654435761u + (d + 1) * 2246822519u;
  code = (code ^ (code >> 16)) * 3266489917u;
  return static_cast<int>(code >> 20) / 2048.0f - 1.0f;
}

__global__ void
set_fields(int nx, int ny, int nz, int axis, int begin, int size, int fields, gpufftComplex* grid)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const int length[] = {nx, ny, nz};
  const int a = (axis + 1) % 3, b = (axis + 2) % 3;
  int pos[3];
  pos[a] = i % length[a];
  pos[b] = i / length[a] % length[b];
  pos[axis] = begin + i / (length[a] * length[b]);
  const int g = pos[0] + nx * (pos[1] + ny * pos[2]);
  for (int d = 0; d < fields; ++d)
    grid[d * size + i] = {sample(g, d), sentinel};
}

__global__ void
scale_spectrum(int size, int fields, int volume, const gpufftComplex* rho, gpufftComplex* result)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    for (int d = 0; d < fields; ++d) {
      const float scale = (d + 1) / (256.0f * volume);
      result[d * size + i] = {rho[i].x * scale, rho[i].y * scale};
    }
  }
}

void make_fields(
  DistributedFFT& fft,
  DistributedFFT& inverse,
  const FFTLayout& layout,
  const int mesh[3],
  int fields,
  bool roundtrip)
{
  if (roundtrip)
    fft.forward();
  for (int p = 0; p < layout.partitions(); ++p) {
    CHECK(gpuSetDevice(inverse.device(p)));
    const auto stream = inverse.stream(p);
    if (roundtrip) {
      gpuEvent_t ready;
      CHECK(gpuEventCreateWithFlags(&ready, gpuEventDisableTiming));
      CHECK(gpuEventRecord(ready, fft.stream(p)));
      CHECK(gpuStreamWaitEvent(stream, ready, 0));
      CHECK(gpuEventDestroy(ready));
      const int size = layout.output(p).elements;
      if (size) {
        scale_spectrum<<<(size + 127) / 128, 128, 0, stream>>>(
          size, fields, mesh[0] * mesh[1] * mesh[2], fft.spectrum(p), inverse.spectrum(p));
        GPU_CHECK_KERNEL
      }
    } else {
      const auto slab = layout.input(p);
      if (slab.count) {
        set_fields<<<(slab.elements + 127) / 128, 128, 0, stream>>>(
          mesh[0],
          mesh[1],
          mesh[2],
          layout.axis(2),
          slab.begin,
          slab.elements,
          fields,
          inverse.grid(p));
        GPU_CHECK_KERNEL
      }
    }
  }
  if (roundtrip)
    inverse.inverse();
  CHECK(gpuSetDevice(0));
}

__global__ void poison_grid(size_t size, gpufftComplex* grid)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size)
    grid[i] = {sentinel, sentinel};
}

// Independent centered cardinal B-spline of degree four.
double spline(double x)
{
  const int coefficient[6] = {1, -5, 10, -10, 5, -1};
  double w = 0.0;
  for (int i = 0; i < 6; ++i) {
    const double t = std::max(0.0, x + 2.5 - i);
    w += coefficient[i] * t * t * t * t;
  }
  return w / 24;
}

struct Error {
  double point = 0.0;
  double charge = 0.0;
  double field = 0.0;
  double adjoint = 0.0;
};

struct Reference {
  std::vector<double> atom;
  double grid_dot[10] = {};
  double atom_dot[10] = {};
  double scale[10] = {};
};

void check_grid(
  DistributedFFT& fft,
  const int mesh[3],
  int axis,
  int count,
  const std::vector<float>& scaled,
  bool neutralize,
  int fields,
  bool roundtrip,
  Reference& ref,
  Error& error)
{
  const int size = mesh[0] * mesh[1] * mesh[2];
  std::vector<double> reference(size), magnitude(size);
  struct Node {
    int index;
    double weight;
  };
  std::vector<Node> support;
  support.reserve(n * 125);
  double expected = 0.0, absolute = 0.0;
  for (int i = 0; i < n; ++i) {
    const double q = i + 1 - (neutralize ? (n + 1) / 2 : 0);
    expected += q;
    absolute += std::abs(q);
    int index[3][5];
    double w[3][5];
    for (int d = 0; d < 3; ++d) {
      const double s = scaled[3 * i + d];
      const int j = static_cast<int>(std::floor(s + 0.5));
      for (int k = 0; k < 5; ++k) {
        const int node = j + k - 2;
        index[d][k] = (node + mesh[d]) % mesh[d];
        w[d][k] = spline(s - node);
      }
    }
    for (int z = 0; z < 5; ++z) {
      for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
          const int g = index[0][x] + mesh[0] * (index[1][y] + mesh[1] * index[2][z]);
          const double weight = w[0][x] * w[1][y] * w[2][z];
          support.push_back({g, weight});
          const double value = q * weight;
          reference[g] += value;
          magnitude[g] += std::abs(value);
        }
      }
    }
  }

  const int axes[3][2] = {{1, 2}, {2, 0}, {0, 1}};
  const int a = axes[axis][0], b = axes[axis][1];
  double actual = 0.0;
  int visited = 0;
  for (int p = 0; p < count; ++p) {
    const int first = p * mesh[axis] / count, end = (p + 1) * mesh[axis] / count;
    if (first == end)
      continue;
    CHECK(gpuSetDevice(fft.device(p)));
    std::vector<gpufftComplex> host((end - first) * mesh[b] * mesh[a]);
    CHECK(gpuMemcpyAsync(
      host.data(),
      fft.grid(p),
      host.size() * sizeof(gpufftComplex),
      gpuMemcpyDeviceToHost,
      fft.stream(p)));
    CHECK(gpuStreamSynchronize(fft.stream(p)));
    int pos[3] = {};
    for (int k = first; k < end; ++k) {
      pos[axis] = k;
      for (int j = 0; j < mesh[b]; ++j) {
        pos[b] = j;
        for (int i = 0; i < mesh[a]; ++i) {
          pos[a] = i;
          const auto v = host[((k - first) * mesh[b] + j) * mesh[a] + i];
          const int g = pos[0] + mesh[0] * (pos[1] + mesh[1] * pos[2]);
          assert(std::isfinite(v.x) && v.y == 0.0f);
          error.point =
            std::max(error.point, std::abs(v.x - reference[g]) / std::max(1.0, magnitude[g]));
          reference[g] = v.x;
          actual += v.x;
          ++visited;
        }
      }
    }
  }
  CHECK(gpuSetDevice(0));
  assert(visited == size);
  error.charge = std::max(error.charge, std::abs(actual - expected) / absolute);

  // The round trip produces (d+1) * rho / 256. Other frames use independent fields.
  ref.atom.resize(n * fields);
  std::vector<double> field(size);
  for (int d = 0; d < fields; ++d) {
    for (int g = 0; g < size; ++g) {
      field[g] = roundtrip ? (d + 1) * reference[g] / 256.0 : sample(g, d);
      const double term = reference[g] * field[g];
      ref.grid_dot[d] += term;
      ref.scale[d] += std::abs(term);
    }
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < 125; ++k) {
        const auto node = support[125 * i + k];
        ref.atom[i * fields + d] += node.weight * field[node.index];
      }
    }
  }
}

void check(int count, int axis, int fields, bool emulate)
{
  const bool wide = count == 8;
  const bool crossing = axis == 0 && !wide;
  const double length = wide ? 258.9 : (crossing ? 116.4 : (axis == 1 ? 99.0 : 125.0));
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 24.0;
  box.cpu_h[4 * axis] = length;
  if (axis != 0)
    box.cpu_h[1] = 7.0;
  box.get_inverse();
  int mesh[3] = {24, 20, 28};
  mesh[axis] = wide ? 270 : (crossing ? 120 : (axis == 1 ? 100 : 5));
  const FFTLayout layout(mesh, axis, count, 1);

  GPU_Vector<int> type(n);
  GPU_Vector<double> position(3 * n), potential(n, 0.0), force(3 * n, 0.0), virial(9 * n, 0.0);
  const AtomArrays atoms{type, position, potential, force, virial};
  std::vector<int> id(n);
  for (int i = 0; i < n; ++i)
    id[i] = i;
  type.copy_from_host(id.data());

  Partition partition;
  partition.initialize(count, emulate, n);
  DistributedFFT fft, inverse;
  inverse.prepare(FFTLayout(mesh, axis, count, fields), emulate);
  PPPMMesh map;
  Error error;
  std::vector<GPU_Vector<float>> charge(count), output(count);
  int direction = axis;
  const int frames = wide ? 2 : (crossing ? 4 : 1);
  for (int frame = 0; frame < frames; ++frame) {
    const bool sparse = frame == 2;
    const bool neutralize = frame != 3;
    std::vector<double> xyz(3 * n);
    std::vector<float> scaled(3 * n);
    std::vector<int> target(n);
    for (int i = 0; i < n; ++i) {
      double f[3] = {(i % 13 + 0.25) / 13.0, (i % 17 + 0.25) / 17.0, (i % 19 + 0.25) / 19.0};
      double x = (i % 113 + 0.25) / 113.0 * length;
      if (wide) {
        if (i == 0)
          x = frame ? 220.02 : 220.51;
      } else if (sparse) {
        x = i == 0 ? 115.6 : 1.0 + (i % 49);
      } else if (crossing) {
        const double special[] = {
          frame == 3 ? 114.64 : 56.01,
          frame == 3 ? 56.85 : (frame == 1 ? 57.73 : 57.70),
          frame == 1 ? 0.01 : 116.39,
          115.6,
          frame == 1 ? 56.02 : 55.99};
        if (i < 5)
          x = special[i];
      } else if (axis == 2 && i == 5) {
        x = 0.5 * length; // Exactly halfway between grid planes 2 and 3.
      } else {
        const double special[] = {31.52, 32.6, 63.01, 65.0, 98.1};
        if (i < 5)
          x = special[i];
      }
      f[axis] = x / length;
      for (int d = 0; d < 3; ++d) {
        const double* h = box.cpu_h + 3 * d;
        xyz[i + n * d] = h[0] * f[0] + h[1] * f[1] + h[2] * f[2];
        scaled[3 * i + d] = static_cast<float>(f[d] * mesh[d]);
      }
      const int k = static_cast<int>(scaled[3 * i + axis] + 0.5f) % mesh[axis];
      int p = 0;
      while (p + 1 < count && k >= (p + 1) * mesh[axis] / count)
        ++p;
      target[i] = p;
      if (frame == 3 && i < 2)
        xyz[i] += i == 0 ? length : -length;
    }
    position.copy_from_host(xyz.data());
    {
      Partition::Step step(partition, n, box, atoms, direction, {6.0, 2});
      Partition::Field local_charge, local_output;
      for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
        const auto part = step.local(p);
        const int owned = part.layout.num_owned();
        if (!charge[p].size()) {
          charge[p].resize(n + 1);
          output[p].resize((n + 1) * fields);
        }
        local_charge.bind(p, charge[p]);
        local_output.bind(p, output[p]);
        charge[p].fill_async(sentinel, part.stream);
        output[p].fill_async(sentinel, part.stream);
        set_charges<<<(owned + 63) / 64, 64, 0, part.stream>>>(
          owned, part.atoms.type.data(), charge[p].data());
        GPU_CHECK_KERNEL
      }
      map.assign(step, layout, box, fields, local_charge, neutralize);
      fft.prepare(layout, emulate);
      for (int p = 0; p < count; ++p) {
        CHECK(gpuSetDevice(fft.device(p)));
        const auto size = layout.input(p).elements;
        if (size) {
          poison_grid<<<(size - 1) / 128 + 1, 128, 0, fft.stream(p)>>>(size, fft.grid(p));
          GPU_CHECK_KERNEL
        }
      }
      map.deposit(step, fft);
      const bool roundtrip = crossing && frame == 3;
      Reference ref;
      check_grid(fft, mesh, axis, count, scaled, neutralize, fields, roundtrip, ref, error);
      if (sparse)
        assert(partition.num_owned(1) == 0 && target[0] == 1);
      make_fields(fft, inverse, layout, mesh, fields, roundtrip);
      map.interpolate(step, inverse, local_output);

      int remote = 0;
      double sum = 0;
      std::vector<int> seen(n, 0);
      for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
        const auto part = step.local(p);
        CHECK(gpuStreamSynchronize(part.stream));
        const int owned = part.layout.num_owned();
        std::vector<int> ids(owned);
        CHECK(gpuMemcpy(
          ids.data(), part.atoms.type.data(), owned * sizeof(int), gpuMemcpyDeviceToHost));
        std::vector<float> q(n + 1), result((n + 1) * fields);
        charge[p].copy_to_host(q.data());
        output[p].copy_to_host(result.data());
        for (int i = 0; i < owned; ++i) {
          const int j = ids[i];
          assert(j >= 0 && j < n && ++seen[j] == 1);
          if (frame == 3 && j < 2)
            assert(p == 0);
          if (wide && j == 0)
            assert(p == 7 && target[j] == 6);
          if (crossing && frame == 1 && j == 4)
            assert(p == 0);
          if (crossing && frame < 2 && j == 1)
            assert(p == 1 && target[j] == frame);
          const float value = j + 1 - (neutralize ? (n + 1) / 2 : 0);
          assert(q[i] == value);
          sum += q[i];
          remote += target[j] != p;
          for (int d = 0; d < fields; ++d) {
            const double v = result[i * fields + d];
            assert(std::isfinite(v));
            error.field = std::max(error.field, std::abs(v - ref.atom[j * fields + d]));
            ref.atom_dot[d] += value * v;
          }
        }
        for (int i = owned; i <= n; ++i) {
          assert(q[i] == sentinel);
          for (int d = 0; d < fields; ++d)
            assert(result[i * fields + d] == sentinel);
        }
      }
      for (int v : seen)
        assert(v == 1);
      assert(remote > 0);
      for (int d = 0; d < fields; ++d) {
        const double residual = std::abs(ref.grid_dot[d] - ref.atom_dot[d]);
        error.adjoint = std::max(error.adjoint, residual / std::max(1.0, ref.scale[d]));
      }
      assert(sum == (neutralize ? 0.0 : n * (n + 1) / 2.0));
      partition.set_device(0);
      step.collect();
    }
  }
  const bool ok =
    error.point < 1.e-5 && error.charge < 5.e-7 && error.field < 1.e-5 && error.adjoint < 1.e-6;
  std::printf(
    "PPPM interpolate %s P=%d axis=%c fields=%d frames=%d grid=%.3g charge=%.3g field=%.3g "
    "adjoint=%.3g %s\n",
    emulate ? "logical" : "physical",
    count,
    "xyz"[axis],
    fields,
    frames,
    error.point,
    error.charge,
    error.field,
    error.adjoint,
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
  check(2, 0, 4, true);
  check(3, 1, 10, true);
  check(4, 2, 4, true);
  check(8, 0, 10, true);
  if (devices >= 2)
    check(2, 0, 4, false);
  std::puts("PPPM interpolation, adjoint identity and FFT round trip: PASS");
}
