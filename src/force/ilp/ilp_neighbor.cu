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
  Hekai Bu: Initial implementation.
------------------------------------------------------------------------------*/

#include "ilp_neighbor.cuh"
#include <algorithm>
#include <cmath>

constexpr double ILP_NORMAL_CUTOFF_SQ = 50.0;

static int list_size(int n, int required)
{
  const int limit = INT_MAX / n;
  if (required > limit) {
    report_neighbor_error("ILP neighbor list exceeds the indexing limit.");
  }
  return n * std::min(limit, required + required / 10);
}

void ILP_Data::initialize(int n, int normal_capacity, double rc)
{
  if (n <= 0 || n > INT_MAX / 9) {
    PRINT_INPUT_ERROR("ILP atom count exceeds the supported index range.");
  }
  manager.initialize_auto(rc, n);
  NN.resize(n);
  grow(1);
  ilp_NN.resize(n);
  ilp_NL.resize(n * normal_capacity);
  ilp_reverse.resize(ilp_NL.size());
  f12x_ilp_neigh.resize(ilp_NL.size());
  f12y_ilp_neigh.resize(ilp_NL.size());
  f12z_ilp_neigh.resize(ilp_NL.size());
}

void ILP_Data::grow(int required)
{
  NL.resize(list_size(NN.size(), required));
  reduce_NL.resize(NL.size());
  f12x.resize(NL.size());
  f12y.resize(NL.size());
  f12z.resize(NL.size());
}

void ILP_Intra_Data::initialize(
  ILP_Data& ilp, int n, int normal_capacity, double rc, double intra_rc)
{
  if (!(rc > 0) || !std::isfinite(rc) || !(intra_rc > 0) || !std::isfinite(intra_rc)) {
    PRINT_INPUT_ERROR("ILP cutoffs must be finite and positive.");
  }
  candidate_radius = std::max({rc, intra_rc, std::sqrt(ILP_NORMAL_CUTOFF_SQ)});
  ilp.initialize(n, normal_capacity, candidate_radius);
  inter_cutoff_sq = rc * rc;
  intra_cutoff_sq = intra_rc * intra_rc;
  NN.resize(n);
  NL.resize(n);
  status.resize(1, {});
}

void ILP_Neighbor_Status::check() const
{
  if (normal_limit) {
    char message[160];
    snprintf(
      message,
      sizeof(message),
      "ILP normal neighbor count for atom %d exceeds the limit of %d.",
      atom,
      normal_limit);
    report_neighbor_error(message);
  }
  if (missing) {
    report_neighbor_error("Missing reverse ILP neighbor.");
  }
}

struct ILP_List {
  int* counts;
  int* list;
  int capacity;
  int* required;

  __device__ void add(int i, int j, int n, int& count) const
  {
    if (count < capacity) {
      list[count * n + i] = j;
    }
    ++count;
  }

  __device__ void finish(int i, int count) const
  {
    if (count > capacity) {
      atomicMax(required, count);
      count = 0;
    }
    counts[i] = count;
  }
};

struct ILP_Pair_Lists {
  const int* layer;
  double inter_cutoff_sq, intra_cutoff_sq;
  ILP_List inter, intra;
};

static __device__ double
distance_sq(const Box& box, const double* x, const double* y, const double* z, int i, int j)
{
  double dx = x[j] - x[i];
  double dy = y[j] - y[i];
  double dz = z[j] - z[i];
  apply_mic(box, dx, dy, dz);
  return dx * dx + dy * dy + dz * dz;
}

static __global__ void filter_ilp_neighbors(
  int n,
  Box box,
  const int* counts,
  const int* list,
  ILP_Pair_Lists pairs,
  const int* type,
  ILP_Normal_Para para,
  const double* x,
  const double* y,
  const double* z,
  int* normal_counts,
  int* normal_list,
  const int* sublayer,
  ILP_Neighbor_Status* status)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  int inter = 0, intra = 0;
  int neighbors[MAX_ILP_NEIGHBOR_TMD];
  int count = 0;
  const int t = type[i];
  const bool tmd = para.tmd[t];
  const int limit = tmd ? MAX_ILP_NEIGHBOR_TMD : MAX_ILP_NEIGHBOR_CBN;
  for (int k = 0; k < counts[i]; ++k) {
    const int j = list[static_cast<size_t>(k) * n + i];
    const double r2 = distance_sq(box, x, y, z, i, j);
    if (pairs.layer) {
      if (pairs.layer[i] != pairs.layer[j]) {
        if (r2 < pairs.inter_cutoff_sq) {
          pairs.inter.add(i, j, n, inter);
        }
        continue;
      }
      if (r2 < pairs.intra_cutoff_sq) {
        pairs.intra.add(i, j, n, intra);
      }
      if (r2 >= ILP_NORMAL_CUTOFF_SQ) {
        continue;
      }
    }
    const int u = type[j];
    if (sublayer[i] != sublayer[j] || (tmd && t != u)) {
      continue;
    }
    if (r2 < para.cutoff_sq[t][u] && r2 != 0.0) {
      if (count == limit) {
        if (atomicCAS(&status->normal_limit, 0, limit) == 0) {
          status->atom = i;
        }
        return;
      }
      neighbors[count++] = j;
    }
  }
  if (pairs.layer) {
    pairs.inter.finish(i, inter);
    pairs.intra.finish(i, intra);
  }
  if (tmd && count > 1) {
    const double cutoff = para.cutoff_sq[t][t];
    int first = 0;
    if (count < MAX_ILP_NEIGHBOR_TMD) {
      for (int j = 0; j < count; ++j) {
        int adjacent = 0;
        for (int k = 0; k < count; ++k) {
          const double r2 = distance_sq(box, x, y, z, neighbors[j], neighbors[k]);
          if (r2 != 0.0 && r2 < cutoff) {
            ++adjacent;
          }
        }
        if (adjacent == 1) {
          first = j;
          break;
        }
      }
    }
    for (int k = 0; k < count; ++k) {
      const int j = neighbors[first];
      normal_list[k * n + i] = j;
      neighbors[first] = -1;
      first = k + 1 < count && neighbors[k + 1] >= 0 ? k + 1 : -1;
      for (int m = 0; m < count; ++m) {
        if (neighbors[m] < 0) {
          continue;
        }
        if (first < 0) {
          first = m;
        }
        const double r2 = distance_sq(box, x, y, z, j, neighbors[m]);
        if (r2 >= 1.0e-6 && r2 < cutoff) {
          first = m;
          break;
        }
      }
    }
  } else {
    for (int k = 0; k < count; ++k) {
      normal_list[k * n + i] = neighbors[k];
    }
  }
  normal_counts[i] = count;
}

static __device__ void find_reverse(
  int n, int i, const int* counts, const int* list, int* reverse, ILP_Neighbor_Status* status)
{
  for (int k = 0; k < counts[i]; ++k) {
    const int index = i + k * n;
    const int j = list[index];
    int lo = 0, hi = counts[j] - 1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      const int other = list[j + mid * n];
      if (other == i) {
        if (reverse) {
          reverse[index] = mid;
        }
        break;
      }
      if (other < i) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (lo > hi) {
      atomicExch(&status->missing, 1);
      return;
    }
  }
}

static __global__ void build_reduce_neighbor_list(
  int n,
  const int* counts,
  const int* list,
  int* reverse,
  const int* intra_counts,
  const int* intra_list,
  const int* normal_counts,
  const int* normal_list,
  int* normal_reverse,
  ILP_Neighbor_Status* status)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || status->overflow() || status->normal_limit) {
    return;
  }
  find_reverse(n, i, counts, list, reverse, status);
  find_reverse(n, i, intra_counts, intra_list, nullptr, status);
  for (int k = 0; k < normal_counts[i]; ++k) {
    const int index = i + k * n;
    const int j = normal_list[index];
    int m = 0;
    while (m < normal_counts[j] && normal_list[j + m * n] != i) {
      ++m;
    }
    if (m == normal_counts[j]) {
      atomicExch(&status->missing, 1);
      return;
    }
    normal_reverse[index] = m;
  }
}

void ILP_Data::find_normal_neighbors(
  const Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const int* sublayer,
  const int* radial_NN,
  const int* radial_NL,
  ILP_Neighbor_Status* status)
{
  const int n = NN.size();
  const double* x = position.data();
  filter_ilp_neighbors<<<(n - 1) / 128 + 1, 128>>>(
    n,
    box,
    radial_NN,
    radial_NL,
    ILP_Pair_Lists{},
    type.data(),
    normal,
    x,
    x + n,
    x + 2 * n,
    ilp_NN.data(),
    ilp_NL.data(),
    sublayer,
    status);
  GPU_CHECK_KERNEL
}

void ILP_Data::build_reverse(const int* intra_NN, const int* intra_NL, ILP_Neighbor_Status* status)
{
  const int n = NN.size();
  const int blocks = (n - 1) / 128 + 1;
  build_reduce_neighbor_list<<<blocks, 128>>>(
    n,
    NN.data(),
    NL.data(),
    reduce_NL.data(),
    intra_NN,
    intra_NL,
    ilp_NN.data(),
    ilp_NL.data(),
    ilp_reverse.data(),
    status);
  GPU_CHECK_KERNEL
}

void ILP_Intra_Data::update(
  ILP_Data& ilp,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  const int* layer,
  const int* sublayer)
{
  const int n = NN.size();
  ilp.manager.update(n, box, position);
  const double* x = position.data();
  for (int pass = 0; pass < 2; ++pass) {
    ILP_Pair_Lists pairs = {
      layer,
      inter_cutoff_sq,
      intra_cutoff_sq,
      {ilp.NN.data(), ilp.NL.data(), int(ilp.NL.size() / n), &status.data()->inter},
      {NN.data(), NL.data(), int(NL.size() / n), &status.data()->intra}};
    filter_ilp_neighbors<<<(n - 1) / 128 + 1, 128>>>(
      n,
      box,
      ilp.manager.get_candidate_NN().data(),
      ilp.manager.get_candidate_NL().data(),
      pairs,
      type.data(),
      ilp.normal,
      x,
      x + n,
      x + 2 * n,
      ilp.ilp_NN.data(),
      ilp.ilp_NL.data(),
      sublayer,
      status.data());
    GPU_CHECK_KERNEL
    ilp.build_reverse(NN.data(), NL.data(), status.data());
    ILP_Neighbor_Status result;
    status.copy_to_host(&result);
    result.check();
    if (!result.overflow()) {
      if (f12x.size() < NL.size()) {
        f12x.resize(NL.size());
        f12y.resize(NL.size());
        f12z.resize(NL.size());
      }
      return;
    }
    if (pass) {
      report_neighbor_error("Failed to grow ILP neighbor lists.");
    }
    if (result.inter) {
      ilp.grow(result.inter);
    }
    if (result.intra) {
      NL.resize(list_size(n, result.intra));
    }
    status.fill({});
  }
}
