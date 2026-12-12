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
  Jiahui Liu: Short-range ZBL repulsion.
  Hekai Bu: Binary search for reverse neighbors in the single-precision force kernel.
------------------------------------------------------------------------------*/

#pragma once
#include "nep_hessian_neighbor.cuh"
#include "utilities/common.cuh"
#include "utilities/nep_utilities.cuh"

namespace nep_hessian
{

static __device__ void add_image_force(int N, int i, int j, const float* f12, double* force)
{
  for (int d = 0; d < 3; ++d) {
    atomicAdd(force + d * N + i, double(f12[d]));
    atomicAdd(force + d * N + j, double(-f12[d]));
  }
}

static __global__ void radial_force(
  const NEP_Hessian_Model::ParaMB paramb,
  const NEP_Hessian_Model::ANN annmb,
  int N,
  const Box box,
  const NeighborList neighbors,
  const int* type,
  const float* Fp,
  double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  const int t1 = type[i];
  float sum[3] = {};
  for (int slot = 0; slot < neighbors.count[i]; ++slot) {
    const size_t edge = size_t(slot) * N + i;
    const int j = neighbors.list[edge];
    const int t2 = type[j];
    float r12[3];
    const float d12 = neighbors.displacement(box, N, i, j, edge, r12);
    const float d12inv = 1.0f / d12;
    const float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
    const float rcinv = 1.0f / rc;
    float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    find_fc_and_fcp(rc, rcinv, d12, fc, fcp);
    find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc, fcp, fn, fnp);
    float f12[3] = {}, f21[3] = {};
    for (int n = 0; n <= paramb.n_max_radial; ++n) {
      float gnp12 = 0.0f;
      float gnp21 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_radial; ++k) {
        const int c12 = get_c_index(
          t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
        gnp12 += fnp[k] * annmb.c_type_pair[c12];
        if (!neighbors.image) {
          const int c21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp21 += fnp[k] * annmb.c_type_pair[c21];
        }
      }
      const float tmp12 = Fp[size_t(N) * n + i] * gnp12 * d12inv;
      for (int d = 0; d < 3; ++d)
        f12[d] += tmp12 * r12[d];
      if (!neighbors.image) {
        const float tmp21 = Fp[size_t(N) * n + j] * gnp21 * d12inv;
        for (int d = 0; d < 3; ++d)
          f21[d] -= tmp21 * r12[d];
      }
    }
    if (neighbors.image) {
      add_image_force(N, i, j, f12, force);
    } else {
      for (int d = 0; d < 3; ++d)
        sum[d] += f12[d] - f21[d];
    }
  }
  if (!neighbors.image) {
    for (int d = 0; d < 3; ++d)
      force[d * N + i] += sum[d];
  }
}

static __global__ void angular_force(
  const NEP_Hessian_Model::ParaMB paramb,
  const NEP_Hessian_Model::ANN annmb,
  int N,
  const Box box,
  const NeighborList neighbors,
  const int* type,
  const float* g_Fp,
  const float* g_sum_fxyz,
  float* partial,
  double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;

  float Fp[MAX_DIM_ANGULAR] = {};
  float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
  for (int d = 0; d < paramb.dim_angular; ++d)
    Fp[d] = g_Fp[size_t(N) * (paramb.n_max_radial + 1 + d) + i];
  const int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
  for (int n = 0; n <= paramb.n_max_angular; ++n)
    for (int abc = 0; abc < num_abc; ++abc)
      sum_fxyz[n * NUM_OF_ABC + abc] = g_sum_fxyz[size_t(N) * (n * num_abc + abc) + i];

  const int t1 = type[i];
  for (int slot = 0; slot < neighbors.count[i]; ++slot) {
    const size_t edge = size_t(slot) * N + i;
    const int j = neighbors.list[edge];
    const int t2 = type[j];
    float r12[3];
    const float d12 = neighbors.displacement(box, N, i, j, edge, r12);
    const float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    const float rcinv = 1.0f / rc;
    float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    find_fc_and_fcp(rc, rcinv, d12, fc, fcp);
    find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc, fcp, fn, fnp);
    float f12[3] = {};
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float gn12 = 0.0f;
      float gnp12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_angular; ++k) {
        const int c = get_c_index(
          t1 * paramb.num_types + t2,
          n,
          k,
          paramb.n_max_angular,
          paramb.basis_size_angular,
          paramb.num_c_radial);
        gn12 += fn[k] * annmb.c_type_pair[c];
        gnp12 += fnp[k] * annmb.c_type_pair[c];
      }
      accumulate_f12(
        paramb.L_max,
        paramb.has_q_222,
        paramb.has_q_1111,
        paramb.has_q_112,
        paramb.has_q_123,
        paramb.has_q_233,
        paramb.has_q_134,
        paramb.num_L,
        n,
        paramb.n_max_angular + 1,
        d12,
        r12,
        gn12,
        gnp12,
        Fp,
        sum_fxyz,
        f12);
    }
    if (neighbors.image) {
      add_image_force(N, i, j, f12, force);
    } else {
      for (int d = 0; d < 3; ++d)
        partial[3 * edge + d] = f12[d];
    }
  }
}

static __global__ void
gather_angular_force(int N, const int* count, const int* list, const float* partial, double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  float sum[3] = {};
  for (int slot = 0; slot < count[i]; ++slot) {
    const size_t edge = size_t(slot) * N + i;
    const int j = list[edge];
    int lo = 0, hi = count[j];
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (list[size_t(mid) * N + j] < i)
        lo = mid + 1;
      else
        hi = mid;
    }
    const size_t reverse = size_t(lo) * N + j;
    if (lo == count[j] || list[reverse] != i) {
      printf("Analytic Hessian: missing reverse angular neighbor for atoms %d and %d.\n", i, j);
      gpuTrap();
      return;
    }
    for (int d = 0; d < 3; ++d)
      sum[d] += partial[3 * edge + d] - partial[3 * reverse + d];
  }
  for (int d = 0; d < 3; ++d)
    force[d * N + i] += sum[d];
}

static __global__ void zbl_force(
  const NEP_Hessian_Model::ParaMB paramb,
  const NEP_Hessian_Model::ZBL zbl,
  int N,
  const Box box,
  const NeighborList neighbors,
  const int* type,
  double* energy,
  double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  const int t1 = type[i];
  const int zi = zbl.atomic_numbers[t1];
  const float pow_zi = pow(float(zi), 0.23f);
  float sum[3] = {};
  float pe = 0.0f;
  for (int slot = 0; slot < neighbors.count[i]; ++slot) {
    const size_t edge = size_t(slot) * N + i;
    const int j = neighbors.list[edge];
    const int t2 = type[j];
    float r12[3];
    const float d12 = neighbors.displacement(box, N, i, j, edge, r12);
    const float d12inv = 1.0f / d12;
    const int zj = zbl.atomic_numbers[t2];
    const float a_inv = (pow_zi + pow(float(zj), 0.23f)) * 2.134563f;
    const float zizj = K_C_SP * zi * zj;
    float f, fp;
    if (zbl.flexible) {
      const int lo = min(t1, t2);
      const int hi = max(t1, t2);
      const int index = lo * zbl.num_types - lo * (lo - 1) / 2 + hi - lo;
      find_f_and_fp_zbl(zbl.para + 10 * index, zizj, a_inv, d12, d12inv, f, fp);
    } else {
      float rc_inner = zbl.rc_inner;
      float rc_outer = zbl.rc_outer;
      if (paramb.use_typewise_cutoff_zbl) {
        rc_outer = min(
          (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
          rc_outer);
        rc_inner = 0.0f;
      }
      find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
    }
    const float f2 = fp * d12inv * 0.5f;
    const float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
    if (neighbors.image) {
      add_image_force(N, i, j, f12, force);
    } else {
      for (int d = 0; d < 3; ++d)
        sum[d] += f12[d] - (-r12[d] * f2);
    }
    pe += f * 0.5f;
  }
  if (!neighbors.image) {
    for (int d = 0; d < 3; ++d)
      force[d * N + i] += sum[d];
  }
  energy[i] += pe;
}

static void compute_forces(
  int N,
  const Box& box,
  const GPU_Vector<int>& type,
  const NEP_Hessian_Model& model,
  const Neighbors& neighbors,
  const GPU_Vector<float>& Fp,
  const GPU_Vector<float>& sum_fxyz,
  GPU_Vector<double>& energy,
  GPU_Vector<double>& force)
{
  const auto radial = neighbors.radial();
  const auto angular = neighbors.angular();
  constexpr int block = 64;
  const int grid = (N - 1) / block + 1;
  radial_force<<<grid, block>>>(
    model.paramb, model.annmb, N, box, radial, type.data(), Fp.data(), force.data());
  GPU_CHECK_KERNEL

  GPU_Vector<float> partial(angular.image ? 0 : 3 * neighbors.NL_angular.size());
  angular_force<<<grid, block>>>(
    model.paramb,
    model.annmb,
    N,
    box,
    angular,
    type.data(),
    Fp.data(),
    sum_fxyz.data(),
    partial.data(),
    force.data());
  GPU_CHECK_KERNEL
  if (!angular.image) {
    gather_angular_force<<<grid, block>>>(
      N, angular.count, angular.list, partial.data(), force.data());
    GPU_CHECK_KERNEL
  }
  if (model.zbl.enabled) {
    zbl_force<<<grid, block>>>(
      model.paramb, model.zbl, N, box, angular, type.data(), energy.data(), force.data());
    GPU_CHECK_KERNEL
  }
}

} // namespace nep_hessian
