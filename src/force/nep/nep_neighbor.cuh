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
#include "force/neighbor.cuh"
#include <algorithm>
#include <cmath>

using NEP_Neighbor_Error = Neighbor_Error;

inline int nep_neighbor_capacity(int count)
{
  const int margin = std::max(4, 1 + (count - 1) / 10);
  return count + std::min(margin, INT_MAX - count);
}

template <typename ParaMB, typename Model>
inline void set_nep_neighbor_limits(ParaMB& paramb, const Model& model, bool verbose = false)
{
  paramb.MN_radial = nep_neighbor_capacity(model.max_radial);
  paramb.MN_angular = nep_neighbor_capacity(model.max_angular);
  if (verbose) {
    printf("    MN_radial = %d.\n", model.max_radial);
    printf("    MN_angular = %d.\n", model.max_angular);
  }
}

inline void check_nep_neighbors(GPU_Vector<NEP_Neighbor_Error>& error, gpuStream_t stream = nullptr)
{
  if (!error.size())
    report_neighbor_error("Missing NEP neighbor error buffer.");
  NEP_Neighbor_Error result;
  if (stream) {
    error.copy_to_host_async(&result, stream);
    CHECK(gpuStreamSynchronize(stream));
  } else {
    error.copy_to_host(&result);
  }
  result.check();
}

inline NEP_Neighbor_Error*
nep_neighbor_error_buffer(const Force_Domain& domain, GPU_Vector<NEP_Neighbor_Error>& local)
{
  if (domain.pending_error || !domain.stream)
    return neighbor_error_buffer(domain);
  if (!local.size()) {
    local.resize(1);
    local.fill_async({}, domain.stream);
  }
  return local.data();
}

inline void check_nep_stream(const Force_Domain& domain, GPU_Vector<NEP_Neighbor_Error>& local)
{
  if (domain.stream && !domain.pending_error)
    check_nep_neighbors(local, domain.stream);
}

inline size_t get_nep_plane_size(int atoms, int radial, int angular)
{
  const size_t size = static_cast<size_t>(atoms) * std::max(radial, angular);
  if (size > INT_MAX) {
    report_neighbor_error("Small-box NEP neighbor lists exceed the supported index range.");
  }
  return size;
}

struct NEP_Small_Box_Data {
  GPU_Vector<int> NN_radial;
  GPU_Vector<int> NL_radial;
  GPU_Vector<int> NN_angular;
  GPU_Vector<int> NL_angular;
  GPU_Vector<float> r12;

  void resize(int n, int radial, int angular)
  {
    const size_t plane = get_nep_plane_size(n, radial, angular);
    if (NN_radial.size() == static_cast<size_t>(n) && NL_radial.size() == plane)
      return;
    NN_radial.resize(n);
    NL_radial.resize(plane);
    NN_angular.resize(n);
    NL_angular.resize(plane);
    r12.resize(plane * 6);
  }
};

using NEP_Expanded_Box = Expanded_Box;

inline bool get_nep_expanded_box(int N, double rc, const Box& box, NEP_Expanded_Box& ebox)
{
  if (!box.is_small_box(rc + NEIGHBOR_SKIN))
    return false;
  const auto status = ebox.initialize(box, rc, N);
  if (status == Expanded_Box::InvalidImages)
    report_neighbor_error("Invalid NEP small-box image count.");
  if (status == Expanded_Box::InvalidBox)
    report_neighbor_error("Invalid NEP expanded box.");
  if (status == Expanded_Box::InvalidInverse)
    report_neighbor_error("Non-finite NEP expanded box inverse.");
  return true;
}

struct NEP_Cutoffs {
  float radial, angular;
};

template <typename ParaMB>
inline __device__ NEP_Cutoffs get_nep_cutoffs(const ParaMB& paramb, int t1, int t2)
{
  return {
    (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f,
    (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f};
}

template <typename ParaMB>
static __global__ void gpu_find_nep_neighbors_large_box(
  ParaMB paramb,
  const int num_centers,
  const size_t candidate_stride,
  const size_t center_stride,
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
  if (n1 >= num_centers) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];
  const int t1 = g_type[n1];
  int count_radial = 0;
  int count_angular = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[candidate_stride * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic_for_neighbor(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    const auto cutoff = get_nep_cutoffs(paramb, t1, g_type[n2]);
    if (d12_square >= cutoff.radial * cutoff.radial) {
      continue;
    }
    if (count_radial < paramb.MN_radial) {
      g_NL_radial[center_stride * count_radial + n1] = n2;
    }
    ++count_radial;
    if (d12_square < cutoff.angular * cutoff.angular) {
      if (count_angular < paramb.MN_angular) {
        g_NL_angular[center_stride * count_angular + n1] = n2;
      }
      ++count_angular;
    }
  }

  if (count_radial > paramb.MN_radial || count_angular > paramb.MN_angular) {
    error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
    count_radial = count_angular = 0;
  }
  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

template <typename ParaMB>
static __global__ void gpu_find_nep_neighbors_small_box(
  ParaMB paramb,
  const int N,
  const Box box,
  const NEP_Expanded_Box ebox,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_NN_radial,
  int* g_NL_radial,
  int* g_NN_angular,
  int* g_NL_angular,
  float* g_x12_radial,
  float* g_y12_radial,
  float* g_z12_radial,
  float* g_x12_angular,
  float* g_y12_angular,
  float* g_z12_angular,
  NEP_Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const double x1 = g_x[n1];
    const double y1 = g_y[n1];
    const double z1 = g_z[n1];
    const int t1 = g_type[n1];
    if (!isfinite(float(x1)) || !isfinite(float(y1)) || !isfinite(float(z1))) {
      error->record(NEP_Neighbor_Error::Position, n1, 0, 0);
      g_NN_radial[n1] = g_NN_angular[n1] = 0;
      return;
    }
    int count_radial = 0;
    int count_angular = 0;
    for (int n2 = 0; n2 < N; ++n2) {
      const auto cutoff = get_nep_cutoffs(paramb, t1, g_type[n2]);
      for (int ia = 0; ia < ebox.num_cells[0]; ++ia) {
        for (int ib = 0; ib < ebox.num_cells[1]; ++ib) {
          for (int ic = 0; ic < ebox.num_cells[2]; ++ic) {
            if (ia == 0 && ib == 0 && ic == 0 && n1 == n2) {
              continue;
            }

            const double dx = box.cpu_h[0] * ia + box.cpu_h[1] * ib + box.cpu_h[2] * ic;
            const double dy = box.cpu_h[3] * ia + box.cpu_h[4] * ib + box.cpu_h[5] * ic;
            const double dz = box.cpu_h[6] * ia + box.cpu_h[7] * ib + box.cpu_h[8] * ic;
            float x12, y12, z12;
            apply_mic_and_cast_to_float(
              box, ebox, g_x[n2] - x1 + dx, g_y[n2] - y1 + dy, g_z[n2] - z1 + dz, x12, y12, z12);
            const float distance_square = x12 * x12 + y12 * y12 + z12 * z12;
            if (distance_square < cutoff.radial * cutoff.radial) {
              if (count_radial < paramb.MN_radial) {
                const int index = count_radial * N + n1;
                g_NL_radial[index] = n2;
                g_x12_radial[index] = x12;
                g_y12_radial[index] = y12;
                g_z12_radial[index] = z12;
              }
              ++count_radial;
            }
            if (distance_square < cutoff.angular * cutoff.angular) {
              if (count_angular < paramb.MN_angular) {
                const int index = count_angular * N + n1;
                g_NL_angular[index] = n2;
                g_x12_angular[index] = x12;
                g_y12_angular[index] = y12;
                g_z12_angular[index] = z12;
              }
              ++count_angular;
            }
          }
        }
      }
    }
    if (count_radial > paramb.MN_radial || count_angular > paramb.MN_angular) {
      error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
      count_radial = count_angular = 0;
    }
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
  }
}

template <typename ParaMB, typename Data>
inline void find_nep_neighbors_large_box(
  const ParaMB& paramb,
  const Force_Domain& domain,
  const Candidate_List& candidates,
  Data& data,
  NEP_Neighbor_Error* error)
{
  if (!error)
    report_neighbor_error("Missing NEP neighbor error buffer.");
  const int n = domain.num_centers;
  gpu_find_nep_neighbors_large_box<<<(n - 1) / 64 + 1, 64, 0, domain.stream>>>(
    paramb,
    n,
    candidates.stride,
    static_cast<size_t>(n),
    domain.box,
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + 2 * domain.position_stride,
    candidates.NN,
    candidates.NL,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    error);
  GPU_CHECK_KERNEL
}

template <typename ParaMB, typename Data>
inline void find_nep_neighbors_small_box(
  const ParaMB& paramb,
  const Force_Domain& domain,
  const NEP_Expanded_Box& ebox,
  Data& data,
  NEP_Neighbor_Error* error)
{
  if (!error)
    report_neighbor_error("Missing NEP neighbor error buffer.");
  const int n = domain.num_owned;
  const size_t plane = data.r12.size() / 6;
  float* r12 = data.r12.data();
  gpu_find_nep_neighbors_small_box<<<(n - 1) / 64 + 1, 64, 0, domain.stream>>>(
    paramb,
    n,
    domain.box,
    ebox,
    domain.type,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + 2 * domain.position_stride,
    data.NN_radial.data(),
    data.NL_radial.data(),
    data.NN_angular.data(),
    data.NL_angular.data(),
    r12,
    r12 + plane,
    r12 + plane * 2,
    r12 + plane * 3,
    r12 + plane * 4,
    r12 + plane * 5,
    error);
  GPU_CHECK_KERNEL
}

template <typename ParaMB, typename Data>
inline void find_nep_neighbors_large_box(
  const ParaMB& paramb,
  const int N,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  NeighborManager& neighbor,
  Data& data,
  GPU_Vector<NEP_Neighbor_Error>& error)
{
  neighbor.update(N, box, position);
  const Force_Domain domain{
    N,
    N,
    N,
    static_cast<size_t>(N),
    box,
    type.data(),
    position.data(),
    nullptr,
    nullptr,
    nullptr,
    nullptr};
  find_nep_neighbors_large_box(paramb, domain, candidate_list(neighbor, N), data, error.data());
  check_nep_neighbors(error);
}

template <typename ParaMB, typename Data>
inline void find_nep_neighbors_small_box(
  const ParaMB& paramb,
  const int N,
  const Box& box,
  const NEP_Expanded_Box& ebox,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  Data& data,
  GPU_Vector<NEP_Neighbor_Error>& error)
{
  const Force_Domain domain{
    N,
    N,
    N,
    static_cast<size_t>(N),
    box,
    type.data(),
    position.data(),
    nullptr,
    nullptr,
    nullptr,
    nullptr};
  find_nep_neighbors_small_box(paramb, domain, ebox, data, error.data());
  check_nep_neighbors(error);
}
