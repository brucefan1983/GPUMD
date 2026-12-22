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

#include "ilp_force_reduction.cuh"
#include "ilp_neighbor.cuh"
#include "ilp_nep.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>

static int list_size(int n, int required)
{
  const int limit = INT_MAX / n;
  if (required > limit) {
    report_neighbor_error("ILP neighbor list exceeds the indexing limit.");
  }
  return n * std::min(limit, required + required / 10);
}

static int resized_list_size(int n, const GPU_Vector<int>& counts, const GPU_Vector<int>& list)
{
  const int capacity = counts.size() ? static_cast<int>(list.size() / counts.size()) : 1;
  return n * std::min(capacity, INT_MAX / n);
}

void ILP_Data::set_cutoffs(int i, int j, double normal_rc, double inter_rc, double& rc)
{
  if (
    !std::isfinite(float(normal_rc)) || normal_rc < 0 || !std::isfinite(float(inter_rc)) ||
    inter_rc < 0) {
    PRINT_INPUT_ERROR("ILP normal and interlayer cutoffs must be finite and nonnegative.");
  }
  normal.cutoff_sq[i][j] = float(normal_rc) * float(normal_rc);
  const float bound = normal.cutoff_sq[i][j] * (1.0f + 4.0f * FLT_EPSILON) + FLT_MIN;
  normal.max_cutoff_sq = std::max(normal.max_cutoff_sq, bound);
  max_normal_rc_ = std::max(max_normal_rc_, normal_rc);
  rc = std::max(rc, inter_rc);
}

void ILP_Data::initialize(int n, int normal_capacity, double rc, double intra_rc)
{
  if (!(rc > 0) || !std::isfinite(rc) || !(intra_rc > 0) || !std::isfinite(intra_rc)) {
    PRINT_INPUT_ERROR("ILP cutoffs must be finite and positive.");
  }
  if (intra_rc > rc) {
    PRINT_INPUT_ERROR("ILP intralayer cutoff exceeds the maximum interlayer cutoff.");
  }
  if (max_normal_rc_ > rc) {
    PRINT_INPUT_ERROR("ILP normal cutoff exceeds the maximum interlayer cutoff.");
  }
  inter_cutoff_sq = rc * rc;
  if (n <= 0 || n > INT_MAX / 9) {
    PRINT_INPUT_ERROR("ILP atom count exceeds the supported index range.");
  }
  resize_inter(resized_list_size(n, NN, NL));
  NN.resize_reuse(n);
  ilp_NN.resize_reuse(n);
  ilp_NL.resize_reuse(n * normal_capacity);
  ilp_reverse.resize_reuse(ilp_NL.size());
  f12x_ilp_neigh.resize_reuse(ilp_NL.size());
  f12y_ilp_neigh.resize_reuse(ilp_NL.size());
  f12z_ilp_neigh.resize_reuse(ilp_NL.size());
}

void ILP_Data::resize_inter(int slots)
{
  NL.resize_reuse(slots);
  reduce_NL.resize_reuse(NL.size());
  f12x.resize_reuse(NL.size());
  f12y.resize_reuse(NL.size());
  f12z.resize_reuse(NL.size());
}

void ILP_Intra_Data::initialize(
  ILP_Data& ilp, int n, int normal_capacity, double rc, double intra_rc)
{
  ilp.initialize(n, normal_capacity, rc, intra_rc);
  intra_cutoff_sq = intra_rc * intra_rc;
  NL.resize_reuse(resized_list_size(n, NN, NL));
  NN.resize_reuse(n);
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

struct ILP_Intra_List {
  using Real = double;
  static constexpr bool include_inter_cutoff = false;

  double cutoff_sq;
  ILP_List list;
  int count = 0;

  __device__ void initialize(int, int) {}

  __device__ void add(int i, int j, int n, double r2)
  {
    if (r2 < cutoff_sq) {
      list.add(i, j, n, count);
    }
  }

  __device__ void finish(int i) { list.finish(i, count); }
};

struct ILP_NEP_Lists {
  using Real = float;
  static constexpr bool include_inter_cutoff = true;

  const int* nep_map;
  const int* type_map;
  const int* type;
  const int* group;
  const float* parameters;
  int num_types;
  bool check_group;
  bool distributed;
  int owned;
  int* radial_counts;
  int* radial_list;
  int* angular_counts;
  int* angular_list;
  ILP_NEP_Status* status;

  int model = 0, radial_capacity = 0, angular_capacity = 0;
  float radial_cutoff_sq = 0.0f, angular_cutoff_sq = 0.0f;
  int radial = 0, angular = 0;

  __device__ void initialize(int i, int t)
  {
    model = nep_map[group[i]];
    if (type_map[model * num_types + t] < 0) {
      atomicExch(&status->invalid_type, 1);
    }
    const float* p = parameters + model * H_PAR_OFFSET;
    const int* p_int = reinterpret_cast<const int*>(p);
    radial_capacity = p_int[MNR];
    angular_capacity = p_int[MNA];
    radial_cutoff_sq = p[RCR] * p[RCR];
    angular_cutoff_sq = p[RCA] * p[RCA];
  }

  __device__ void add(int i, int j, int n, float r2)
  {
    if (r2 < radial_cutoff_sq) {
      if (j >= n && i < owned) {
        atomicExch(&status->ilp.missing, 1);
      }
      if (
        (check_group && nep_map[group[j]] != model) ||
        (j >= n && type_map[model * num_types + type[j]] < 0)) {
        atomicExch(&status->invalid_type, 1);
      }
      if (radial < radial_capacity) {
        radial_list[radial * n + i] = j;
      }
      ++radial;
      if (r2 < angular_cutoff_sq) {
        if (angular < angular_capacity) {
          angular_list[angular * n + i] = j;
        }
        ++angular;
      }
    }
  }

  __device__ void finish(int i)
  {
    if (distributed) {
      if (radial > radial_capacity || angular > angular_capacity) {
        gpuTrap();
      }
    } else {
      status->nep.check_counts(i, radial, angular, radial_capacity, angular_capacity);
    }
    radial_counts[i] = radial <= radial_capacity ? radial : 0;
    angular_counts[i] = angular <= angular_capacity ? angular : 0;
  }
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

template <typename Intra>
static __global__ void filter_ilp_neighbors(
  int n,
  size_t candidate_stride,
  const int* global_id,
  Box box,
  const int* __restrict__ counts,
  const int* __restrict__ list,
  const int* layer,
  typename Intra::Real inter_cutoff_sq,
  ILP_List inter,
  Intra intra,
  const int* __restrict__ type,
  ILP_Normal_Para para,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  int* normal_counts,
  int* normal_list,
  const int* sublayer,
  ILP_Neighbor_Status* status)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  int inter_count = 0;
  int neighbors[MAX_ILP_NEIGHBOR_TMD];
  int count = 0;
  const int t = type[i];
  intra.initialize(i, t);
  const bool tmd = para.tmd[t];
  const int limit = tmd ? MAX_ILP_NEIGHBOR_TMD : MAX_ILP_NEIGHBOR_CBN;
  const int num_candidates = counts[i];
  const int layer_i = layer[i];
  const int sublayer_i = sublayer[i];
  const double xi = x[i], yi = y[i], zi = z[i];
  using Real = typename Intra::Real;
  size_t index = i;
  for (int k = 0; k < num_candidates; ++k, index += candidate_stride) {
    const int j = list[index];
    double dx = x[j] - xi;
    double dy = y[j] - yi;
    double dz = z[j] - zi;
    apply_mic(box, dx, dy, dz);
    const Real r2 = Real(dx) * Real(dx) + Real(dy) * Real(dy) + Real(dz) * Real(dz);
    if (layer_i != layer[j]) {
      if (Intra::include_inter_cutoff ? r2 <= inter_cutoff_sq : r2 < inter_cutoff_sq) {
        inter.add(i, j, n, inter_count);
      }
      continue;
    }
    intra.add(i, j, n, r2);
    if (r2 > para.max_cutoff_sq) {
      continue;
    }
    const int u = type[j];
    if (sublayer_i != sublayer[j] || (tmd && t != u)) {
      continue;
    }
    const double normal_r2 = dx * dx + dy * dy + dz * dz;
    if (normal_r2 < para.cutoff_sq[t][u] && normal_r2 != 0.0) {
      if (count == limit) {
        if (atomicCAS(&status->normal_limit, 0, limit) == 0) {
          status->atom = global_id ? global_id[i] : i;
        }
        return;
      }
      neighbors[count++] = j;
    }
  }
  inter.finish(i, inter_count);
  intra.finish(i);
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
  int n,
  int i,
  const int* global_id,
  const int* counts,
  const int* list,
  int* reverse,
  ILP_Neighbor_Status* status)
{
  const int target = global_id ? global_id[i] : i;
  for (int k = 0; k < counts[i]; ++k) {
    const int index = i + k * n;
    const int j = list[index];
    if (j >= n) {
      atomicExch(&status->missing, 1);
      return;
    }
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
      if ((global_id ? global_id[other] : other) < target) {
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
  int owned,
  int n,
  const int* global_id,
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
  if (i >= owned || status->overflow() || status->normal_limit) {
    return;
  }
  find_reverse(n, i, global_id, counts, list, reverse, status);
  find_reverse(n, i, global_id, intra_counts, intra_list, nullptr, status);
  for (int k = 0; k < normal_counts[i]; ++k) {
    const int index = i + k * n;
    const int j = normal_list[index];
    if (j >= n) {
      atomicExch(&status->missing, 1);
      return;
    }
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

template <typename Intra>
static void filter_neighbors(
  ILP_Data& ilp,
  const Force_Domain& domain,
  const Candidate_List& candidates,
  const ILP_Layers& layers,
  Intra intra,
  ILP_Neighbor_Status* status)
{
  const int n = domain.num_centers;
  const double* x = domain.position;
  ILP_List inter = {ilp.NN.data(), ilp.NL.data(), int(ilp.NL.size() / n), &status->inter};
  filter_ilp_neighbors<<<(n - 1) / 128 + 1, 128, 0, domain.stream>>>(
    n,
    candidates.stride,
    layers.global_id,
    domain.box,
    candidates.NN,
    candidates.NL,
    layers.layer,
    ilp.inter_cutoff_sq,
    inter,
    intra,
    domain.type,
    ilp.normal,
    x,
    x + domain.position_stride,
    x + 2 * domain.position_stride,
    ilp.ilp_NN.data(),
    ilp.ilp_NL.data(),
    layers.sublayer,
    status);
  GPU_CHECK_KERNEL
}

void ILP_Data::build_reverse(
  const Force_Domain& domain,
  const int* global_id,
  const int* intra_NN,
  const int* intra_NL,
  ILP_Neighbor_Status* status)
{
  const int blocks = (domain.num_owned - 1) / 128 + 1;
  build_reduce_neighbor_list<<<blocks, 128, 0, domain.stream>>>(
    domain.num_owned,
    domain.num_centers,
    global_id,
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

void ILP_Data::reduce_forces(const Force_Domain& domain)
{
  const int n = domain.num_owned;
  reduce_force_many_body<<<(n - 1) / 128 + 1, 128, 0, domain.stream>>>(
    n,
    domain.num_centers,
    domain.box,
    NN.data(),
    NL.data(),
    reduce_NL.data(),
    ilp_NN.data(),
    ilp_NL.data(),
    ilp_reverse.data(),
    domain.position,
    domain.position + domain.position_stride,
    domain.position + 2 * domain.position_stride,
    domain.force,
    domain.force + n,
    domain.force + 2 * n,
    domain.virial,
    f12x.data(),
    f12y.data(),
    f12z.data(),
    f12x_ilp_neigh.data(),
    f12y_ilp_neigh.data(),
    f12z_ilp_neigh.data());
  GPU_CHECK_KERNEL
}

void ILP_Intra_Data::update(
  ILP_Data& ilp,
  const Force_Domain& domain,
  const Candidate_List& candidates,
  const ILP_Layers& layers)
{
  const int n = domain.num_centers;
  if (!status.size()) {
    status.resize(1);
    status.fill_async({}, domain.stream);
  }
  for (int pass = 0; pass < 2; ++pass) {
    ILP_Intra_List intra = {
      intra_cutoff_sq, {NN.data(), NL.data(), int(NL.size() / n), &status.data()->intra}};
    filter_neighbors(ilp, domain, candidates, layers, intra, status.data());
    ilp.build_reverse(domain, layers.global_id, NN.data(), NL.data(), status.data());
    ILP_Neighbor_Status result;
    status.copy_to_host_async(&result, domain.stream);
    CHECK(gpuStreamSynchronize(domain.stream));
    result.check();
    if (!result.overflow()) {
      if (f12x.size() != NL.size()) {
        f12x.resize_reuse(NL.size());
        f12y.resize_reuse(NL.size());
        f12z.resize_reuse(NL.size());
      }
      return;
    }
    if (pass) {
      report_neighbor_error("Failed to grow ILP neighbor lists.");
    }
    if (result.inter) {
      ilp.resize_inter(list_size(n, result.inter));
    }
    if (result.intra) {
      NL.resize_reuse(list_size(n, result.intra));
    }
    status.fill_async({}, domain.stream);
  }
}

void ILP_NEP::update_neighbors(
  const Force_Domain& domain,
  const Candidate_List& candidates,
  const ILP_Layers& layers,
  const int* nep_group)
{
  const int n = domain.num_centers;
  if (!neighbor_error_.size()) {
    neighbor_error_.resize(1);
    neighbor_error_.fill_async({}, domain.stream);
  }
  auto* status = neighbor_error_.data();
  ILP_NEP_Lists intra = {
    nep_map_.data(),
    type_map_.data(),
    domain.type,
    nep_group,
    reinterpret_cast<const float*>(h_parambs_),
    int(type_map_cpu_.size() / num_nep_),
    nep_group != layers.layer,
    layers.global_id != nullptr,
    domain.num_owned,
    nep_data_.NN_radial.data(),
    nep_data_.NL_radial.data(),
    nep_data_.NN_angular.data(),
    nep_data_.NL_angular.data(),
    status};
  for (int pass = 0; pass < 2; ++pass) {
    filter_neighbors(ilp_data_, domain, candidates, layers, intra, &status->ilp);
    ilp_data_.build_reverse(
      domain,
      layers.global_id,
      nep_data_.NN_angular.data(),
      nep_data_.NL_angular.data(),
      &status->ilp);
    ILP_NEP_Status result;
    neighbor_error_.copy_to_host_async(&result, domain.stream);
    CHECK(gpuStreamSynchronize(domain.stream));
    result.nep.check();
    if (result.invalid_type) {
      report_neighbor_error(
        "ILP-NEP requires a consistent NEP model and element map within each layer.");
    }
    result.ilp.check();
    if (!result.ilp.inter) {
      break;
    }
    if (pass) {
      report_neighbor_error("Failed to grow the ILP interlayer neighbor list.");
    }
    ilp_data_.resize_inter(list_size(n, result.ilp.inter));
    neighbor_error_.fill_async({}, domain.stream);
  }
}
