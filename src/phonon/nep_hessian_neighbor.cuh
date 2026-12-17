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

static __device__ double wrap_fractional(double s, int periodic)
{
  if (periodic) {
    if (s < 0.0)
      s -= floor(s);
    else if (s > 1.0)
      s = (s - ceil(s)) + 1.0;
  }
  return s;
}

static __global__ void wrap_positions(int N, Box box, const double* input, double* position)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N)
    return;
  const double x = input[n];
  const double y = input[n + N];
  const double z = input[n + 2 * N];
  const double sx =
    wrap_fractional(box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z, box.pbc_x);
  const double sy =
    wrap_fractional(box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z, box.pbc_y);
  const double sz =
    wrap_fractional(box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z, box.pbc_z);
  position[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
  position[n + N] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
  position[n + 2 * N] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
}

static __global__ void find_neighbor_list_large_box(
  NEP_Hessian_Model::ParaMB paramb,
  const int N,
  const Box box,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_radial,
  int* g_NL_radial,
  int* g_NN_angular,
  int* g_NL_angular,
  NEP_Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];
  int t1 = g_type[n1];
  int count_radial = 0;
  int count_angular = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    int t2 = g_type[n2];
    float rc_radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
    float rc_angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    if (d12_square >= rc_radial * rc_radial) {
      continue;
    }
    if (count_radial < paramb.MN_radial) {
      g_NL_radial[static_cast<size_t>(N) * count_radial + n1] = n2;
    }
    ++count_radial;
    if (d12_square < rc_angular * rc_angular) {
      if (count_angular < paramb.MN_angular) {
        g_NL_angular[static_cast<size_t>(N) * count_angular + n1] = n2;
      }
      ++count_angular;
    }
  }

  error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

static bool expand_box(
  const double rc, const Box& box, NEP_Hessian_Model::ExpandedBox& ebox, std::string& error)
{
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    if (thickness > 10 * rc) {
      error = "Analytic Hessian requires a larger periodic box when another direction exceeds 10 "
              "radial cutoffs.";
      return false;
    }
    const double cells = periodic[d] ? std::ceil(2.0 * rc / thickness) : 1.0;
    if (!(cells >= 1.0 && cells <= std::numeric_limits<int>::max())) {
      error = "Analytic Hessian: invalid periodic image count.";
      return false;
    }
    ebox.num_cells[d] = static_cast<int>(cells);
    for (int axis = 0; axis < 3; ++axis)
      ebox.h[axis * 3 + d] = box.cpu_h[axis * 3 + d] * ebox.num_cells[d];
  }
  ebox.h[9] = ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7];
  ebox.h[10] = ebox.h[2] * ebox.h[7] - ebox.h[1] * ebox.h[8];
  ebox.h[11] = ebox.h[1] * ebox.h[5] - ebox.h[2] * ebox.h[4];
  ebox.h[12] = ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8];
  ebox.h[13] = ebox.h[0] * ebox.h[8] - ebox.h[2] * ebox.h[6];
  ebox.h[14] = ebox.h[2] * ebox.h[3] - ebox.h[0] * ebox.h[5];
  ebox.h[15] = ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6];
  ebox.h[16] = ebox.h[1] * ebox.h[6] - ebox.h[0] * ebox.h[7];
  ebox.h[17] = ebox.h[0] * ebox.h[4] - ebox.h[1] * ebox.h[3];
  double det = ebox.h[0] * (ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7]) +
               ebox.h[1] * (ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8]) +
               ebox.h[2] * (ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6]);
  if (!std::isfinite(det) || det == 0.0) {
    error = "Analytic Hessian: invalid expanded box.";
    return false;
  }
  for (int n = 9; n < 18; ++n)
    ebox.h[n] /= det;
  return true;
}

static __device__ void apply_mic_small_box(
  const Box& box, const NEP_Hessian_Model::ExpandedBox& ebox, float& x12, float& y12, float& z12)
{
  float sx12 = ebox.h[9] * x12 + ebox.h[10] * y12 + ebox.h[11] * z12;
  float sy12 = ebox.h[12] * x12 + ebox.h[13] * y12 + ebox.h[14] * z12;
  float sz12 = ebox.h[15] * x12 + ebox.h[16] * y12 + ebox.h[17] * z12;
  if (box.pbc_x == 1)
    sx12 -= nearbyint(sx12);
  if (box.pbc_y == 1)
    sy12 -= nearbyint(sy12);
  if (box.pbc_z == 1)
    sz12 -= nearbyint(sz12);
  x12 = ebox.h[0] * sx12 + ebox.h[1] * sy12 + ebox.h[2] * sz12;
  y12 = ebox.h[3] * sx12 + ebox.h[4] * sy12 + ebox.h[5] * sz12;
  z12 = ebox.h[6] * sx12 + ebox.h[7] * sy12 + ebox.h[8] * sz12;
}

static __global__ void find_neighbor_list_small_box(
  NEP_Hessian_Model::ParaMB paramb,
  const int N,
  const Box box,
  const NEP_Hessian_Model::ExpandedBox ebox,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_NN_radial,
  int* g_NL_radial,
  int* g_NN_angular,
  int* g_NL_angular,
  float* r12,
  const int capacity,
  NEP_Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const size_t plane = static_cast<size_t>(capacity) * N;
    float x1 = g_x[n1];
    float y1 = g_y[n1];
    float z1 = g_z[n1];
    int t1 = g_type[n1];
    if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
      error->record(NEP_Neighbor_Error::Position, n1, 0, 0);
      return;
    }
    int count_radial = 0;
    int count_angular = 0;
    for (int n2 = 0; n2 < N; ++n2) {
      for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
        for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
          for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
            if (ia == 0 && ib == 0 && ic == 0 && n1 == n2) {
              continue;
            }

            float delta[3];
            delta[0] = box.float_h[0] * ia + box.float_h[1] * ib + box.float_h[2] * ic;
            delta[1] = box.float_h[3] * ia + box.float_h[4] * ib + box.float_h[5] * ic;
            delta[2] = box.float_h[6] * ia + box.float_h[7] * ib + box.float_h[8] * ic;

            float x12 = g_x[n2] + delta[0] - x1;
            float y12 = g_y[n2] + delta[1] - y1;
            float z12 = g_z[n2] + delta[2] - z1;

            apply_mic_small_box(box, ebox, x12, y12, z12);

            float distance_square = float(x12 * x12 + y12 * y12 + z12 * z12);

            int t2 = g_type[n2];
            float rc_radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
            float rc_angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;

            if (distance_square < rc_radial * rc_radial) {
              if (count_radial < paramb.MN_radial) {
                g_NL_radial[count_radial * N + n1] = n2;
                r12[count_radial * N + n1] = x12;
                r12[plane + count_radial * N + n1] = y12;
                r12[2 * plane + count_radial * N + n1] = z12;
              }
              ++count_radial;
            }
            if (distance_square < rc_angular * rc_angular) {
              if (count_angular < paramb.MN_angular) {
                g_NL_angular[count_angular * N + n1] = n2;
                r12[3 * plane + count_angular * N + n1] = x12;
                r12[4 * plane + count_angular * N + n1] = y12;
                r12[5 * plane + count_angular * N + n1] = z12;
              }
              ++count_angular;
            }
          }
        }
      }
    }
    error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
  }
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
      for (int d = 0; d < 3; ++d)
        r[d] = position[j + d * N] - position[i + d * N];
      apply_mic(box, r[0], r[1], r[2]);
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
    NEP_Hessian_Model::ExpandedBox ebox{};
    int radial = paramb.MN_radial;
    int angular = paramb.MN_angular;
    if (small) {
      if (!expand_box(rc, box, ebox, error))
        return false;
      int images = N;
      for (int cells : ebox.num_cells) {
        if (cells > INT_MAX / images) {
          error = "Analytic Hessian: periodic image count exceeds supported index range.";
          return false;
        }
        images *= cells;
      }
      radial = angular = std::min(images, std::max(radial, angular));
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
    const double* x = position.data();
    const double* y = x + N;
    const double* z = y + N;
    if (small) {
      find_neighbor_list_small_box<<<grid, block>>>(
        paramb,
        N,
        box,
        ebox,
        type.data(),
        x,
        y,
        z,
        NN_radial.data(),
        NL_radial.data(),
        NN_angular.data(),
        NL_angular.data(),
        r12.data(),
        radial,
        neighbor_error.data());
      GPU_CHECK_KERNEL
    } else {
      NeighborManager candidates;
      Box grid_box = box;
      candidates.initialize(rc, N, radial);
      candidates.update(N, grid_box, position);
      find_neighbor_list_large_box<<<grid, block>>>(
        paramb,
        N,
        box,
        type.data(),
        x,
        y,
        z,
        candidates.get_candidate_NN().data(),
        candidates.get_candidate_NL().data(),
        NN_radial.data(),
        NL_radial.data(),
        NN_angular.data(),
        NL_angular.data(),
        neighbor_error.data());
      GPU_CHECK_KERNEL
    }
    check_nep_neighbors(neighbor_error);
    return true;
  }
};

} // namespace nep_hessian
