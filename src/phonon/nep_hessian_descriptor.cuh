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

#pragma once
#include "nep_hessian_neighbor.cuh"
#include "utilities/nep_utilities.cuh"

namespace nep_hessian
{

constexpr int max_descriptor_dim = 256;

static __global__ void find_descriptors(
  const NEP_Hessian_Model::ParaMB paramb,
  const NEP_Hessian_Model::ANN annmb,
  const int N,
  const Box box,
  const NeighborList radial,
  const NeighborList angular,
  const int* g_type,
  float* g_q_desc,
  float* g_Fp,
  float* g_sum_fxyz,
  double* g_pe)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N)
    return;
  const int t1 = g_type[n1];
  float q[max_descriptor_dim] = {};

  for (int i1 = 0; i1 < radial.count[n1]; ++i1) {
    const size_t edge = size_t(N) * i1 + n1;
    const int n2 = radial.list[edge];
    float r12[3];
    const float d12 = radial.displacement(box, N, n1, n2, edge, r12);
    int t2 = g_type[n2];
    float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
    float rcinv = 1.0f / rc;
    float fc12;
    find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
    float fn12[MAX_NUM_N];
    find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
    for (int n = 0; n <= paramb.n_max_radial; ++n) {
      float gn12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_radial; ++k) {
        int c_index = get_c_index(
          t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
        gn12 += fn12[k] * annmb.c_type_pair[c_index];
      }
      q[n] += gn12;
    }
  }

  for (int n = 0; n <= paramb.n_max_angular; ++n) {
    float s[NUM_OF_ABC] = {0.0f};
    for (int i1 = 0; i1 < angular.count[n1]; ++i1) {
      const size_t edge = size_t(N) * i1 + n1;
      const int n2 = angular.list[edge];
      float r12[3];
      const float d12 = angular.displacement(box, N, n1, n2, edge, r12);
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      float fc12;
      find_fc(rc, rcinv, d12, fc12, paramb.smooth_cutoff);
      float fn12[MAX_NUM_N];
      find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
      float gn12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_angular; ++k) {
        int c_index = get_c_index(
          t1 * paramb.num_types + t2,
          n,
          k,
          paramb.n_max_angular,
          paramb.basis_size_angular,
          paramb.num_c_radial);
        gn12 += fn12[k] * annmb.c_type_pair[c_index];
      }
      accumulate_s(paramb.L_max, d12, r12[0], r12[1], r12[2], gn12, s);
    }
    find_q(
      paramb.L_max,
      paramb.has_q_222,
      paramb.has_q_1111,
      paramb.has_q_112,
      paramb.has_q_123,
      paramb.has_q_233,
      paramb.has_q_134,
      paramb.n_max_angular + 1,
      n,
      s,
      q + (paramb.n_max_radial + 1));
    const int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
    for (int abc = 0; abc < num_abc; ++abc)
      g_sum_fxyz[size_t(N) * (n * num_abc + abc) + n1] = s[abc];
  }

  for (int d = 0; d < annmb.dim; ++d) {
    q[d] *= annmb.q_scaler[d];
    g_q_desc[size_t(d) * N + n1] = q[d];
  }
  float energy = 0.0f;
  float Fp[max_descriptor_dim] = {};
  apply_ann_one_layer(
    annmb.dim,
    annmb.num_neurons1,
    annmb.w0[t1],
    annmb.b0[t1],
    annmb.w1[t1],
    annmb.b1,
    q,
    energy,
    Fp);
  g_pe[n1] = double(energy) + annmb.energy_reference[t1];
  for (int d = 0; d < annmb.dim; ++d)
    g_Fp[size_t(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
}

} // namespace nep_hessian
