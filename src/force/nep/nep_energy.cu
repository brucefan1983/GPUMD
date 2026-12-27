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
The neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).

Major contributors:
  Zheyong Fan: Initial implementation.
  Zaixu Duan: Additional four-body NEP descriptors.
------------------------------------------------------------------------------*/

#include "nep_model.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_utilities.cuh"

static __global__ void find_energy_nep(
  NEP_Model::ParaMB paramb,
  NEP_Model::ANN annmb,
  const int N,
  const int* g_NN_radial,
  const int* g_NN_angular,
  const int* __restrict__ g_type,
  const int* __restrict__ g_t2_radial,
  const int* __restrict__ g_t2_angular,
  const float* __restrict__ g_x12_radial,
  const float* __restrict__ g_y12_radial,
  const float* __restrict__ g_z12_radial,
  const float* __restrict__ g_x12_angular,
  const float* __restrict__ g_y12_angular,
  const float* __restrict__ g_z12_angular,
  float* g_pe,
  const int* centers,
  int num_centers,
  Neighbor_Error* error)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    if (g_NN_radial[n1] > paramb.MN_radial || g_NN_angular[n1] > paramb.MN_angular) {
      const int atom = centers[n1 % num_centers];
      if (g_NN_radial[n1] > paramb.MN_radial) {
        error->record(Neighbor_Error::TrialRadial, atom, g_NN_radial[n1], paramb.MN_radial);
      } else {
        error->record(Neighbor_Error::TrialAngular, atom, g_NN_angular[n1], paramb.MN_angular);
      }
      g_pe[n1] = 0.0f;
      return;
    }
    int t1 = g_type[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN_radial[n1]; ++i1) {
      const size_t index = size_t(i1) * N + n1;
      float r12[3] = {g_x12_radial[index], g_y12_radial[index], g_z12_radial[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      int t2 = g_t2_radial[index];
      accumulate_nep_radial(paramb, annmb, t1, t2, d12, q);
    }

    // get angular descriptors
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        const size_t index = size_t(i1) * N + n1;
        float r12[3] = {g_x12_angular[index], g_y12_angular[index], g_z12_angular[index]};
        float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        int t2 = g_t2_angular[index];
        float fn12[MAX_NUM_N];
        accumulate_nep_angular(paramb, annmb, t1, t2, d12, r12[0], r12[1], r12[2], n, fn12, s);
      }
      find_nep_angular_descriptor(paramb, n, s, q);
    }

    float Fp[MAX_DIM] = {0.0f};
    const float F = evaluate_nep_ann(annmb, t1, q, Fp);
    g_pe[n1] = F;
  }
}

static __global__ void find_energy_zbl(
  const int N,
  const NEP_Model::ParaMB paramb,
  const NEP_Model::ZBL zbl,
  const int* g_NN,
  const int* __restrict__ g_type,
  const int* g_t2_angular,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_pe)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N && g_NN[n1] <= paramb.MN_angular) {
    float s_pe = 0.0f;
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1];
    float pow_zi = pow(float(zi), 0.23f);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      const size_t index = size_t(i1) * N + n1;
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f, fp;
      int type2 = g_t2_angular[index];
      find_nep_zbl_pair(paramb, zbl, type1, type2, pow_zi, d12, d12inv, f, fp);
      s_pe += f * 0.5f;
    }
    g_pe[n1] += s_pe;
  }
}

void NEP_Model::compute_energy(
  const int N,
  const int* g_NN_radial,
  const int* g_NN_angular,
  const int* g_type,
  const int* g_t2_radial,
  const int* g_t2_angular,
  const float* g_x12_radial,
  const float* g_y12_radial,
  const float* g_z12_radial,
  const float* g_x12_angular,
  const float* g_y12_angular,
  const float* g_z12_angular,
  float* g_pe,
  const int* centers,
  int num_centers) const
{
  find_energy_nep<<<(N - 1) / 64 + 1, 64>>>(
    paramb,
    ann,
    N,
    g_NN_radial,
    g_NN_angular,
    g_type,
    g_t2_radial,
    g_t2_angular,
    g_x12_radial,
    g_y12_radial,
    g_z12_radial,
    g_x12_angular,
    g_y12_angular,
    g_z12_angular,
    g_pe,
    centers,
    num_centers,
    neighbor_error_buffer());
  GPU_CHECK_KERNEL

  if (zbl.enabled) {
    find_energy_zbl<<<(N - 1) / 64 + 1, 64>>>(
      N,
      paramb,
      zbl,
      g_NN_angular,
      g_type,
      g_t2_angular,
      g_x12_angular,
      g_y12_angular,
      g_z12_angular,
      g_pe);
    GPU_CHECK_KERNEL
  }
}
