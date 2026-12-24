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
#include "utilities/gpu_pinned_vector.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

class NEP_Neighbor_Report
{
public:
  void write(
    const Force_Domain& domain,
    GPU_Vector<int>& radial,
    GPU_Vector<int>& angular,
    int radial_limit,
    int angular_limit,
    int& calls,
    int replicas = 1);

private:
  std::vector<int> counts_;
  GPU_Pinned_Vector<int> pinned_;
};

struct NEP_Neighbor_Error {
  enum Kind { Radial = 1, Angular, Position };
  int kind, atom, count, capacity;

  __device__ void record(Kind type, int n, int actual, int limit)
  {
    if (atomicCAS(&kind, 0, static_cast<int>(type)) == 0) {
      atom = n;
      count = actual;
      capacity = limit;
    }
  }

  __device__ void check_counts(int n, int radial, int angular, int max_radial, int max_angular)
  {
    if (radial > max_radial) {
      record(Radial, n, radial, max_radial);
    } else if (angular > max_angular) {
      record(Angular, n, angular, max_angular);
    }
  }

  void check() const
  {
    if (!kind) {
      return;
    }
    char message[200];
    if (kind == Position) {
      snprintf(message, sizeof(message), "Non-finite position for atom %d.", atom);
    } else {
      snprintf(
        message,
        sizeof(message),
        "NEP %s neighbor count for atom %d is %d, exceeding the model limit of %d.",
        kind == Radial ? "radial" : "angular",
        atom,
        count,
        capacity);
    }
    report_neighbor_error(message);
  }
};

inline void check_nep_neighbors(GPU_Vector<NEP_Neighbor_Error>& error, gpuStream_t stream = nullptr)
{
  if (!error.size())
    return;
  NEP_Neighbor_Error result;
  if (stream) {
    error.copy_to_host_async(&result, stream);
    CHECK(gpuStreamSynchronize(stream));
  } else {
    error.copy_to_host(&result);
  }
  result.check();
}

inline int get_nep_image_count(
  int atoms, double rc, const Box& box, int* num_cells, bool limit_thickness = true)
{
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  long long images = atoms;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    if (limit_thickness && thickness > 10 * rc) {
      report_neighbor_error("NEP small box has a direction longer than 10 radial cutoffs. "
                            "Please increase the short periodic direction(s).");
    }
    const double cells = periodic[d] ? std::ceil(2.0 * rc / thickness) : 1;
    if (!(cells >= 1 && cells <= INT_MAX)) {
      report_neighbor_error("Invalid NEP small-box image count.");
    }
    num_cells[d] = static_cast<int>(cells);
    images *= num_cells[d];
    if (images - 1 > INT_MAX) {
      report_neighbor_error("NEP small-box neighbor count exceeds the integer index range.");
    }
  }
  return static_cast<int>(images - 1);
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

struct NEP_Expanded_Box {
  int num_cells[3];
  float h[18];
};

inline bool get_nep_expanded_box(int N, const double rc, const Box& box, NEP_Expanded_Box& ebox)
{
  const bool is_small_box = box.is_small_box(rc + NEIGHBOR_SKIN);
  if (is_small_box) {
    get_nep_image_count(N, rc, box, ebox.num_cells);

    for (int d = 0; d < 3; ++d) {
      for (int i = d; i < 9; i += 3) {
        ebox.h[i] = box.cpu_h[i] * ebox.num_cells[d];
      }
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
      report_neighbor_error("Invalid NEP expanded box.");
    }
    for (int n = 9; n < 18; n++) {
      ebox.h[n] /= det;
      if (!std::isfinite(ebox.h[n])) {
        report_neighbor_error("Non-finite NEP expanded box inverse.");
      }
    }
  }

  return is_small_box;
}

inline __device__ void apply_nep_mic_small_box(
  const Box& box, const NEP_Expanded_Box& ebox, float& x12, float& y12, float& z12)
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
    apply_mic(box, x12, y12, z12);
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

  if (error != nullptr) {
    error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
  } else if (count_radial > paramb.MN_radial || count_angular > paramb.MN_angular) {
    gpuTrap();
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
    float x1 = g_x[n1];
    float y1 = g_y[n1];
    float z1 = g_z[n1];
    const int t1 = g_type[n1];
    if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
      if (error)
        error->record(NEP_Neighbor_Error::Position, n1, 0, 0);
      else
        gpuTrap();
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

            float delta[3];
            delta[0] = box.float_h[0] * ia + box.float_h[1] * ib + box.float_h[2] * ic;
            delta[1] = box.float_h[3] * ia + box.float_h[4] * ib + box.float_h[5] * ic;
            delta[2] = box.float_h[6] * ia + box.float_h[7] * ib + box.float_h[8] * ic;

            float x12 = g_x[n2] + delta[0] - x1;
            float y12 = g_y[n2] + delta[1] - y1;
            float z12 = g_z[n2] + delta[2] - z1;

            apply_nep_mic_small_box(box, ebox, x12, y12, z12);

            float distance_square = float(x12 * x12 + y12 * y12 + z12 * z12);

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
    if (error) {
      error->check_counts(n1, count_radial, count_angular, paramb.MN_radial, paramb.MN_angular);
    } else if (count_radial > paramb.MN_radial || count_angular > paramb.MN_angular) {
      gpuTrap();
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
