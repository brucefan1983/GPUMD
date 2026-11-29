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

/*----------------------------------------------------------------------------80
Descriptor derivatives for Born effective charges and dynamic-source heat currents.
Major contributors:
  Zheyong Fan: Initial implementation of the NEP descriptor and BEC kernels.
------------------------------------------------------------------------------*/

#pragma once

#include "utilities/gpu_macro.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>

inline bool need_nep_peratom_virial(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const auto& t = line.tokens;
    if (t.empty()) {
      continue;
    }
    const auto& command = t[0];
    if (
      command == "compute_hac" || command == "compute_hnemd" || command == "compute_hnemdec" ||
      command == "compute_shc" || command == "compute_gkma" || command == "compute_hnema" ||
      command == "dump_shock_nemd") {
      return true;
    }
    if (command == "compute" && t.size() > 4) {
      if (
        std::find(t.begin() + 4, t.end(), "jp") != t.end() ||
        std::find(t.begin() + 4, t.end(), "virial") != t.end()) {
        return true;
      }
    }
    if (
      (command == "dump_xyz" || command == "dump_netcdf") && t.size() > 3 &&
      std::find(t.begin() + 3, t.end(), "virial") != t.end()) {
      return true;
    }
  }
  return false;
}

inline bool need_nep_peratom_energy(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const auto& t = line.tokens;
    if (t.empty()) {
      continue;
    }
    if (t[0] == "compute" && t.size() > 4) {
      if (
        std::find(t.begin() + 4, t.end(), "jk") != t.end() ||
        std::find(t.begin() + 4, t.end(), "potential") != t.end()) {
        return true;
      }
    }
    if (
      (t[0] == "dump_xyz" || t[0] == "dump_netcdf") && t.size() > 3 &&
      std::find(t.begin() + 3, t.end(), "potential") != t.end()) {
      return true;
    }
  }
  return false;
}

struct BEC_Gradient {
  float* bec_;

  __device__ void
  add(int N, int center, int neighbor, const float displacement[3], const float gradient[3]) const
  {
    // The BEC output uses row-major order.
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        const float value = 0.5f * (displacement[row] * gradient[col]);
        const int offset = (3 * row + col) * N;
        atomicAdd(bec_ + center + offset, value);
        atomicAdd(bec_ + neighbor + offset, -value);
      }
    }
  }
};

struct Heat_Gradient {
  const float* moment_;
  double* virial_;

  __device__ void
  add(int N, int center, int neighbor, const float[3], const float gradient[3]) const
  {
    if (center == neighbor) {
      return;
    }
    // grad(p_center) with respect to this bond's neighbor has the opposite
    // sign to its contribution at the center. Their total virial is zero.
    const int component[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
    for (int row = 0; row < 3; ++row) {
      const float moment = moment_[center + row * N];
      for (int col = 0; col < 3; ++col) {
        const double value = double(moment * gradient[col]);
        const int offset = component[row][col] * N;
        atomicAdd(virial_ + neighbor + offset, value);
        atomicAdd(virial_ + center + offset, -value);
      }
    }
  }
};
