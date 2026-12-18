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

// Zheyong Fan: Fixed-charge partitioned PPPM checks.

#include "force/pppm_partition.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#ifdef NDEBUG
#error "Run the PPPM solver checks with assertions enabled."
#endif

#ifdef GPUMD_PPPM_REFERENCE
#define PPPM OriginalPPPM
#include "baseline/pppm.cuh"
#undef PPPM
#else
using OriginalPPPM = PPPM;
#endif

namespace
{
constexpr int n = 257;
constexpr float alpha = 0.42f;
constexpr float sentinel = -8192.0f;

__host__ __device__ float charge(int i, float delta)
{
  return (i * 197 % n - 128) / 256.0f + (i == 0 ? delta : (i == 1 ? -delta : 0.0f));
}

__global__ void set_charge(int owned, const int* id, float offset, float delta, float* q)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < owned)
    q[i] = charge(id[i], delta) + offset;
}

double check(const char* name, int i, double value, double ref, double atol, double rtol = 0.0)
{
  const double diff = std::abs(value - ref);
  if (!std::isfinite(diff) || diff > atol + rtol * std::abs(ref)) {
    std::fprintf(stderr, "%s[%d] got %.12g expected %.12g diff %.3g\n", name, i, value, ref, diff);
    std::exit(1);
  }
  return diff;
}

struct Result {
  float d[n];
  double e[n], f[3 * n], w[9 * n];
  double energy = 0.0, tensor[6] = {}, mean = 0.0;
};

struct Output {
  GPU_Vector<float> q{n, sentinel}, d{n, sentinel};
  GPU_Vector<double> e, f, w;

  explicit Output(double initial) : e(n, initial), f(3 * n, initial), w(9 * n, initial) {}

  Result read(float delta)
  {
    Result r;
    float actual[n];
    q.copy_to_host(actual);
    d.copy_to_host(r.d);
    e.copy_to_host(r.e);
    f.copy_to_host(r.f);
    w.copy_to_host(r.w);
    // Single starts at 3. Partitioned starts at 1 globally and 2 locally.
    for (double& value : r.e)
      value -= 3.0;
    for (double& value : r.f)
      value -= 3.0;
    for (double& value : r.w)
      value -= 3.0;
    double dot = 0.0;
    for (int i = 0; i < n; ++i) {
      check("q", i, actual[i], charge(i, delta), 0.0);
      dot += double(actual[i]) * r.d[i];
      r.energy += r.e[i];
      r.mean += r.d[i] / double(n);
      for (int d = 0; d < 6; ++d)
        r.tensor[d] += r.w[i + d * n];
    }
    check("U vs qD/2", 0, r.energy, 0.5 * dot, 2.e-5, 2.e-6);
    for (int d = 0; d < 3; ++d) {
      const auto* start = r.f + d * n;
      check("net force", d, std::accumulate(start, start + n, 0.0), 0.0, 5.e-5);
    }
    return r;
  }
};

struct Error {
  double raw = 0.0, projected = 0.0, force = 0.0, potential = 0.0, virial = 0.0;
  double energy = 0.0, tensor = 0.0;

  void compare(const Result& a, const Result& b, bool same_fields = true)
  {
    for (int i = 0; i < n; ++i) {
      raw = std::max(raw, check("D", i, a.d[i], b.d[i], 1.e-4, 2.e-5));
      projected =
        std::max(projected, check("D-mean", i, a.d[i] - a.mean, b.d[i] - b.mean, 1.e-4, 2.e-5));
      if (same_fields)
        potential = std::max(potential, check("E", i, a.e[i], b.e[i], 1.e-4));
    }
    for (int i = 0; i < 3 * n; ++i)
      force = std::max(force, check("F", i, a.f[i], b.f[i], 5.e-4, 2.e-5));
    if (same_fields)
      for (int i = 0; i < 9 * n; ++i)
        virial = std::max(virial, check("W", i, a.w[i], b.w[i], 2.e-3, 2.e-5));
    energy = std::max(energy, check("total E", 0, a.energy, b.energy, 1.e-4, 2.e-5));
    for (int d = 0; d < 6; ++d)
      tensor = std::max(tensor, check("total W", d, a.tensor[d], b.tensor[d], 2.e-4, 2.e-5));
  }
};

void check_case(PPPMPartition& solver, int count, int axis)
{
  const bool sparse = axis == 2;
  const bool neutralize = axis == 1;
  Box box{};
  box.cpu_h[0] = 19.5;
  box.cpu_h[4] = 23.8;
  box.cpu_h[8] = 27.8;
  const double length[] = {116.4, 97.0, 124.5};
  box.cpu_h[4 * axis] = length[axis];
  if (axis != 0)
    box.cpu_h[1] = 6.0;
  box.get_inverse();

  double xyz[3 * n];
  int ids[n];
  float input[n];
  for (int i = 0; i < n; ++i) {
    ids[i] = i;
    input[i] = charge(i, 0.0f);
    double f[3] = {(i % 13 + 0.25) / 13.0, (i % 17 + 0.25) / 17.0, (i % 19 + 0.25) / 19.0};
    f[axis] = (i % 113 + 0.25) / 113.0;
    if (sparse)
      f[axis] *= 0.4;
    if (axis == 0 && i < 5) {
      const double x[] = {8.0, 89.0, 57.70, 116.39, 55.99};
      f[0] = x[i] / length[axis];
    }
    for (int d = 0; d < 3; ++d) {
      const double* h = box.cpu_h + 3 * d;
      xyz[i + d * n] = h[0] * f[0] + h[1] * f[1] + h[2] * f[2];
    }
  }
  GPU_Vector<int> type(n);
  GPU_Vector<double> position(3 * n);
  type.copy_from_host(ids);
  position.copy_from_host(xyz);
  Partition partition;
  partition.initialize(count, true, n);
  std::vector<GPU_Vector<float>> q(count), derivative(count);
  Result four{};
  for (int fields : {4, 10}) {
    OriginalPPPM original;
    original.initialize(alpha, fields == 10, 1.0);
    PPPM parameters;
    parameters.initialize(alpha, fields == 10, 1.0);
    const auto& para = parameters.update_parameters(n, box);
    auto single = [&]() {
      Output out(3.0);
      out.q.copy_from_host(input);
      original.find_force(n, box, out.q, position, out.d, out.f, out.w, out.e);
      return out.read(0.0f);
    };
    auto distributed = [&](float delta) {
      Output out(1.0);
      const AtomArrays atoms{type, position, out.e, out.f, out.w};
      int direction = axis;
      {
        Partition::Step step(partition, n, box, atoms, direction, {6.0, 2});
        assert(direction == axis && step.is_emulated() && step.num_partitions() == count);
        if (sparse)
          assert(partition.num_owned(count - 1) == 0);
        Partition::Field local_q, local_d;
        for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
          const auto part = step.local(p);
          const int owned = part.layout.num_owned();
          if (!q[p].size()) {
            q[p].resize(n + 1);
            derivative[p].resize(n + 1);
          }
          local_q.bind(p, q[p]);
          local_d.bind(p, derivative[p]);
          q[p].fill_async(sentinel, part.stream);
          derivative[p].fill_async(sentinel, part.stream);
          part.atoms.potential.fill_async(2.0, part.stream);
          part.atoms.force.fill_async(2.0, part.stream);
          part.atoms.virial.fill_async(2.0, part.stream);
          set_charge<<<(owned - 1) / 64 + 1, 64, 0, part.stream>>>(
            owned, part.atoms.type.data(), neutralize ? 0.125f : 0.0f, delta, q[p].data());
          GPU_CHECK_KERNEL
        }
        solver.find_force(step, box, direction, para, fields, local_q, local_d, neutralize);
        step.gather_owned(local_q, out.q);
        step.gather_owned(local_d, out.d);
        for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
          const auto part = step.local(p);
          const int owned = part.layout.num_owned();
          float tail[n + 1];
          for (auto* values : {&q[p], &derivative[p]}) {
            values->copy_to_host(tail, n + 1 - owned, owned);
            for (int i = 0; i <= n - owned; ++i)
              assert(tail[i] == sentinel);
          }
          if (axis == 0) {
            int local_ids[n];
            CHECK(gpuMemcpy(
              local_ids, part.atoms.type.data(), owned * sizeof(int), gpuMemcpyDeviceToHost));
            for (int i = 0; i < owned; ++i)
              if (local_ids[i] < 2)
                assert(local_ids[i] == p);
          }
        }
        partition.set_device(0);
        step.collect();
      }
      return out.read(delta);
    };

    const auto ref = single();
    const auto result = distributed(0.0f);
    Error err;
    err.compare(result, ref);
    if (axis == 0) {
      Error repeat;
      repeat.compare(single(), ref);
      repeat.compare(distributed(0.0f), result);
      std::printf("PPPM repeat fields=%d D=%.3g F=%.3g PASS\n", fields, repeat.raw, repeat.force);
    }
    if (fields == 4) {
      four = result;
      if (axis == 0) {
        constexpr float h = 0.125f;
        const double plus = distributed(h).energy;
        const double minus = distributed(-h).energy;
        const double exact = result.d[0] - result.d[1];
        assert(std::abs(exact) > 0.1);
        const double diff = check("dU/dq", 0, (plus - minus) / (2 * h), exact, 5.e-4, 2.e-5);
        std::printf("PPPM charge finite difference D0-D1=%.6g error=%.3g PASS\n", exact, diff);
      }
    } else {
      Error modes;
      modes.compare(result, four, false);
    }
    std::printf(
      "PPPM logical P=%d axis=%c fields=%d D=%.3g D-mean=%.3g E=%.3g F=%.3g W=%.3g "
      "total_E=%.3g total_W=%.3g PASS\n",
      count,
      "xyz"[axis],
      fields,
      err.raw,
      err.projected,
      err.potential,
      err.force,
      err.virial,
      err.energy,
      err.tensor);
  }
}
} // namespace

int main()
{
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  assert(devices == 1);
  CHECK(gpuSetDevice(0));
  PPPMPartition solver;
  check_case(solver, 2, 0);
  check_case(solver, 3, 1);
  check_case(solver, 4, 2);
  std::puts("PPPM reciprocal solver, 4/10 fields, neutralization and charge derivative: PASS");
}
