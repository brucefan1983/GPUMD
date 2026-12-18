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

// Zheyong Fan: Dispersion zero mode, virial and amplitude derivative.

#include "force/pppm_partition.cuh"
#include "utilities/common.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "Run the dispersion checks with assertions enabled."
#endif

int main()
{
  int devices;
  CHECK(gpuGetDeviceCount(&devices));
  assert(devices == 1);
  CHECK(gpuSetDevice(0));

  // One equal amplitude per mesh node gives a constant mesh. Only k=0 contributes.
  constexpr int nx = 32, ny = 16, nz = 16, n = nx * ny * nz;
  constexpr float alpha = 0.5f, c = 1.5f, h = 0.125f;
  Box box{};
  box.cpu_h[0] = 2 * nx;
  box.cpu_h[4] = 2 * ny;
  box.cpu_h[8] = 2 * nz;
  box.get_inverse();
  std::vector<double> xyz(3 * n);
  for (int i = 0; i < n; ++i) {
    xyz[i] = 2 * (i % nx);
    xyz[n + i] = 2 * (i / nx % ny);
    xyz[2 * n + i] = 2 * (i / (nx * ny));
  }
  GPU_Vector<int> type(n, 0);
  GPU_Vector<double> position(3 * n);
  position.copy_from_host(xyz.data());
  Partition partition;
  partition.initialize(2, true, n);
  PPPM mesh;
  mesh.initialize(alpha, false, 2.0);
  const auto& para = mesh.update_parameters(n, box);
  assert(para.K[0] == nx && para.K[1] == ny && para.K[2] == nz);
  const double g0 = -std::pow(PI, 1.5) * std::pow(alpha, 3) / (6 * box.get_volume());
  const double virial = n * c * c * g0;
  const double energy = virial + std::pow(alpha, 6) * c * c / 12;
  const double derivative = 2 * energy / c;
  PPPMPartition solver;
  GPU_Vector<float> source[2], gradient[2];
  for (int fields : {4, 10}) {
    auto solve = [&](float value) {
      GPU_Vector<double> e(n, 0.), f(3 * n, 0.), w(9 * n, 0.);
      GPU_Vector<float> d(n);
      const AtomArrays atoms{type, position, e, f, w};
      int axis = 0;
      {
        Partition::Step step(partition, n, box, atoms, axis, {3.0, 2});
        Partition::Field amplitude, dc;
        for (int p = step.first_local(); p >= 0; p = step.next_local(p)) {
          const auto part = step.local(p);
          const int owned = part.layout.num_owned();
          if (!source[p].size()) {
            source[p].resize(owned);
            gradient[p].resize(owned);
          }
          amplitude.bind(p, source[p]);
          dc.bind(p, gradient[p]);
          source[p].fill_async(value, part.stream);
        }
        solver.find_force(
          step, box, axis, para, fields, amplitude, dc, false, PPPMChannel::Dispersion);
        step.gather_owned(dc, d);
        partition.set_device(0);
        step.collect();
      }
      std::vector<double> pe(n), force(3 * n), tensor(9 * n);
      std::vector<float> grad(n);
      e.copy_to_host(pe.data());
      double total = 0.0;
      for (double u : pe)
        total += u;
      if (value == c) {
        f.copy_to_host(force.data());
        w.copy_to_host(tensor.data());
        d.copy_to_host(grad.data());
        for (int i = 0; i < n; ++i) {
          assert(std::abs(pe[i] - energy) < 2.e-6);
          assert(std::abs(grad[i] - derivative) < 2.e-6);
          for (int j = 0; j < 3; ++j)
            assert(std::abs(force[i + j * n]) < 2.e-6);
          for (int j = 0; j < 9; ++j)
            assert(std::abs(tensor[i + j * n] - (j < 3 ? virial : 0.0)) < 2.e-6);
        }
      }
      return total / n;
    };
    solve(c);
    const double plus = solve(c + h);
    const double minus = solve(c - h);
    const double error = std::abs((plus - minus) / (2 * h) - derivative);
    assert(error < 5.e-6);
    std::printf(
      "Dispersion P=2 fields=%d zero mode, self, virial and dU/dc error=%.3g PASS\n",
      fields,
      error);
  }
}
