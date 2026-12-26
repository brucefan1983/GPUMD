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
Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#pragma once
#include "force/nep/nep_neighbor.cuh"
#include "nep_hessian_model.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

// Match NEP's choice of expanded-box neighbors for periodic small boxes.
inline bool model_requires_expanded_box(const NEP_Hessian_Model& model, const Box& box)
{
  return box.is_small_box(model.paramb.rc_radial_max + NEIGHBOR_SKIN);
}

namespace nep_hessian
{

static __global__ void wrap_positions(int N, Box box, const double* input, double* position)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N)
    wrap_position(box, n, N, input, position, true);
}

struct NeighborList {
  const int* count;
  const int* list;
  const double* position;
  const float* image;
  size_t plane_size;

  __device__ float displacement(const Box& box, int N, int i, int j, size_t edge, float* r) const
  {
    if (image) {
      for (int d = 0; d < 3; ++d)
        r[d] = image[edge + d * plane_size];
    } else {
      apply_mic_and_cast_to_float(
        box,
        position[j] - position[i],
        position[j + N] - position[i + N],
        position[j + 2 * N] - position[i + 2 * N],
        r[0],
        r[1],
        r[2]);
    }
    return sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  }
};

struct Neighbors {
  GPU_Vector<int> NN_radial, NL_radial, NN_angular, NL_angular;
  GPU_Vector<float> r12;
  GPU_Vector<double> position;

  NeighborList radial() const
  {
    return {NN_radial.data(), NL_radial.data(), position.data(), r12.data(), r12.size() / 6};
  }

  NeighborList angular() const
  {
    const size_t stride = r12.size() / 6;
    return {
      NN_angular.data(),
      NL_angular.data(),
      position.data(),
      stride ? r12.data() + 3 * stride : nullptr,
      stride};
  }

  bool build(
    int N,
    const Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& input,
    const NEP_Hessian_Model& model,
    std::string& error)
  {
    const auto& paramb = model.paramb;
    const double rc = paramb.rc_radial_max;
    const bool small = model_requires_expanded_box(model, box);
    Expanded_Box ebox;
    int radial = paramb.MN_radial;
    int angular = paramb.MN_angular;
    if (small) {
      const auto status = ebox.initialize(box, rc, N);
      if (status != Expanded_Box::Valid) {
        error = status == Expanded_Box::InvalidImages
                  ? "Analytic Hessian: invalid periodic image count."
                  : "Analytic Hessian: invalid expanded box.";
        return false;
      }
      if (ebox.max_neighbors == std::numeric_limits<int>::max()) {
        error = "Analytic Hessian: periodic image count exceeds supported index range.";
        return false;
      }
      radial = angular = std::min(ebox.max_neighbors + 1, std::max(radial, angular));
    } else {
      const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
      const double volume = box.get_volume();
      const double width = 0.5 * (rc + NEIGHBOR_SKIN);
      int grid_size = 1;
      for (int d = 0; d < 3; ++d) {
        if (periodic[d]) {
          const double bins = std::floor((volume / box.get_area(d)) / width);
          if (!(bins >= 1.0 && bins <= (std::numeric_limits<int>::max() - 2) / grid_size)) {
            error = "Analytic Hessian: cell grid exceeds supported index range.";
            return false;
          }
          grid_size *= static_cast<int>(bins);
        }
      }
    }
    if (std::max(radial, angular) > std::numeric_limits<int>::max() / N) {
      error = "Analytic Hessian: neighbor lists exceed supported index range.";
      return false;
    }

    GPU_Vector<NEP_Neighbor_Error> neighbor_error(1, {});
    NN_radial.resize(N);
    NN_angular.resize(N);
    NL_radial.resize(static_cast<size_t>(N) * radial);
    NL_angular.resize(static_cast<size_t>(N) * angular);
    r12.resize(small ? 6 * NL_radial.size() : 0);
    position.resize(input.size());
    const int block = 64;
    const int grid = (N - 1) / block + 1;
    wrap_positions<<<grid, block>>>(N, box, input.data(), position.data());
    GPU_CHECK_KERNEL
    if (small) {
      find_nep_neighbors_small_box(paramb, N, box, ebox, type, position, *this, neighbor_error);
    } else {
      NeighborManager candidates;
      Box grid_box = box;
      candidates.initialize(rc, N, radial);
      find_nep_neighbors_large_box(
        paramb, N, grid_box, type, position, candidates, *this, neighbor_error);
    }
    return true;
  }
};

} // namespace nep_hessian
