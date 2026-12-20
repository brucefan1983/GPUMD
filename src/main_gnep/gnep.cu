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
1. The Gradient-optimized Neuroevolution Potential (GNEP)
Ref: Hongfu Huang, Junhao Peng, Kaiqi Li, Jian Zhou, Zhimei Sun,
Efficient GPU-Accelerated Training of a Neuroevolution Potential with Analytical Gradients,
Computer Physics Communications. 320, 109994 (2026).
2. The neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).

Major contributors:
  Hongfu Huang: Initial implementation.
------------------------------------------------------------------------------*/

#include "dataset.cuh"
#include "device_guard.cuh"
#include "gnep.cuh"
#include "mic.cuh"
#include "parameters.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"

#include "gnep_utilities.cuh"

#include "utilities/gpu_vector.cuh"
#include <algorithm>

static __global__ void gpu_find_neighbor_list(
  const GNEP::ParaMB paramb,
  const int N,
  const int* Na,
  const int* Na_sum,
  const int* g_type,
  const float* __restrict__ g_box,
  const float* __restrict__ g_box_original,
  const int* __restrict__ g_num_cell,
  const float* x,
  const float* y,
  const float* z,
  int* NN_radial,
  int* NL_radial,
  int* NN_angular,
  int* NL_angular,
  float* x12_radial,
  float* y12_radial,
  float* z12_radial,
  float* x12_angular,
  float* y12_angular,
  float* z12_angular)
{
  int N1 = Na_sum[blockIdx.x];
  int N2 = N1 + Na[blockIdx.x];
  for (int n1 = N1 + threadIdx.x; n1 < N2; n1 += blockDim.x) {
    const float* __restrict__ box = g_box + 18 * blockIdx.x;
    const float* __restrict__ box_original = g_box_original + 9 * blockIdx.x;
    const int* __restrict__ num_cell = g_num_cell + 3 * blockIdx.x;
    float x1 = x[n1];
    float y1 = y[n1];
    float z1 = z[n1];
    int t1 = g_type[n1];
    int count_radial = 0;
    int count_angular = 0;
    for (int n2 = N1; n2 < N2; ++n2) {
      for (int ia = 0; ia < num_cell[0]; ++ia) {
        for (int ib = 0; ib < num_cell[1]; ++ib) {
          for (int ic = 0; ic < num_cell[2]; ++ic) {
            if (ia == 0 && ib == 0 && ic == 0 && n1 == n2) {
              continue; // exclude self
            }
            float delta_x = box_original[0] * ia + box_original[1] * ib + box_original[2] * ic;
            float delta_y = box_original[3] * ia + box_original[4] * ib + box_original[5] * ic;
            float delta_z = box_original[6] * ia + box_original[7] * ib + box_original[8] * ic;
            float x12 = x[n2] + delta_x - x1;
            float y12 = y[n2] + delta_y - y1;
            float z12 = z[n2] + delta_z - z1;
            dev_apply_mic(box, x12, y12, z12);
            float distance_square = x12 * x12 + y12 * y12 + z12 * z12;
            int t2 = g_type[n2];
            float rc_radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
            float rc_angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
            if (distance_square < rc_radial * rc_radial) {
              NL_radial[count_radial * N + n1] = n2;
              x12_radial[count_radial * N + n1] = x12;
              y12_radial[count_radial * N + n1] = y12;
              z12_radial[count_radial * N + n1] = z12;
              count_radial++;
            }
            if (distance_square < rc_angular * rc_angular) {
              NL_angular[count_angular * N + n1] = n2;
              x12_angular[count_angular * N + n1] = x12;
              y12_angular[count_angular * N + n1] = y12;
              z12_angular[count_angular * N + n1] = z12;
              count_angular++;
            }
          }
        }
      }
    }
    NN_radial[n1] = count_radial;
    NN_angular[n1] = count_angular;
  }
}

static __global__ void find_descriptors_radial(
  const int N,
  const int max_NN_radial,
  const int* g_NN,
  const int* g_NL,
  const GNEP::ParaMB paramb,
  const GNEP::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_descriptors)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    int neighbor_number = g_NN[n1];
    float q[MAX_NUM_N] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = n1 + N * i1;
      int n2 = g_NL[index];
      float x12 = g_x12[index];
      float y12 = g_y12[index];
      float z12 = g_z12[index];
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12);

      float fn12[MAX_NUM_N];
      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gn12 += fn12[k] * annmb.c[c_index];
        }
        q[n] += gn12;
      }
    }
    for (int n = 0; n <= paramb.n_max_radial; ++n) {
      g_descriptors[n1 + n * N] = q[n];
    }
  }
}

static __global__ void find_descriptors_angular(
  const int N,
  const int* g_NN,
  const int* g_NL,
  const GNEP::ParaMB paramb,
  const GNEP::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_descriptors,
  float* g_sum_fxyz)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    int neighbor_number = g_NN[n1];
    float q[MAX_DIM_ANGULAR] = {0.0f};

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0};
      for (int i1 = 0; i1 < neighbor_number; ++i1) {
        int index = n1 + N * i1;
        int n2 = g_NL[n1 + N * i1];
        float x12 = g_x12[index];
        float y12 = g_y12[index];
        float z12 = g_z12[index];
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
        float rcinv = 1.0f / rc;
        find_fc(rc, rcinv, d12, fc12);
        float fn12[MAX_NUM_N];
        find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = (n * (paramb.basis_size_angular + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2 + paramb.num_c_radial;
          gn12 += fn12[k] * annmb.c[c_index];
        }
        accumulate_s(paramb.L_max, d12, x12, y12, z12, gn12, s);
      }
      find_q(paramb.L_max, paramb.n_max_angular + 1, n, s, q);
      for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
        g_sum_fxyz[(n * NUM_OF_ABC + abc) * N + n1] = s[abc];
      }
    }

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      for (int l = 0; l < paramb.L_max; ++l) {
        int ln = l * (paramb.n_max_angular + 1) + n;
        g_descriptors[n1 + ((paramb.n_max_radial + 1) + ln) * N] = q[ln];
      }
    }
  }
}

GNEP::GNEP(Parameters& para, const std::vector<GNEPDeviceCapacity>& capacities)
{
  paramb.use_typewise_cutoff_zbl = para.use_typewise_cutoff_zbl;
  paramb.typewise_cutoff_zbl_factor = para.typewise_cutoff_zbl_factor;
  paramb.num_types = para.num_types;
  for (int t = 0; t < paramb.num_types; ++t) {
    paramb.rc_radial[t] = para.rc_radial[t];
    paramb.rc_angular[t] = para.rc_angular[t];
  }
  paramb.n_max_radial = para.n_max_radial;
  paramb.n_max_angular = para.n_max_angular;
  paramb.L_max = para.L_max;
  paramb.dim_angular = para.dim_angular;

  paramb.basis_size_radial = para.basis_size_radial;
  paramb.basis_size_angular = para.basis_size_angular;
  paramb.num_types_sq = para.num_types * para.num_types;
  paramb.num_c_radial =
    paramb.num_types_sq * (para.n_max_radial + 1) * (para.basis_size_radial + 1);

  zbl.enabled = para.enable_zbl;
  zbl.flexibled = para.flexible_zbl;
  zbl.rc_inner = para.zbl_rc_inner;
  zbl.rc_outer = para.zbl_rc_outer;
  for (size_t n = 0; n < para.atomic_numbers.size(); ++n) {
    zbl.atomic_numbers[n] = para.atomic_numbers[n]; // starting from 1
  }
  if (zbl.flexibled) {
    zbl.num_types = para.num_types;
    int num_type_zbl = (para.num_types * (para.num_types + 1)) / 2;
    for (int n = 0; n < num_type_zbl * 10; ++n) {
      zbl.para[n] = para.zbl_para[n];
    }
  }

  contexts.reserve(capacities.size());
  for (int device_id = 0; device_id < static_cast<int>(capacities.size()); ++device_id) {
    DeviceGuard guard(device_id);
    std::unique_ptr<DeviceContext> context(new DeviceContext(device_id));
    context->ann.dim = para.dim;
    context->ann.num_neurons1 = para.num_neurons1;
    context->ann.num_para = para.number_of_variables;
    context->ann.num_ann = para.number_of_variables_ann;

    const int max_atoms = std::max(1, capacities[device_id].max_atoms);
    const int max_training_atoms = std::max(1, capacities[device_id].max_training_atoms);
    const int max_configurations = std::max(1, capacities[device_id].max_configurations);
    const int max_radial_pairs = std::max(1, capacities[device_id].max_radial_pairs);
    const int max_angular_pairs = std::max(1, capacities[device_id].max_angular_pairs);
    GNEP_Data& data = context->data;
    data.NN_radial.resize(max_atoms);
    data.NN_angular.resize(max_atoms);
    data.NL_radial.resize(max_radial_pairs);
    data.NL_angular.resize(max_angular_pairs);
    data.x12_radial.resize(max_radial_pairs);
    data.y12_radial.resize(max_radial_pairs);
    data.z12_radial.resize(max_radial_pairs);
    data.x12_angular.resize(max_angular_pairs);
    data.y12_angular.resize(max_angular_pairs);
    data.z12_angular.resize(max_angular_pairs);
    data.descriptors.resize(static_cast<size_t>(max_atoms) * static_cast<size_t>(context->ann.dim));
    data.Fp.resize(static_cast<size_t>(max_atoms) * static_cast<size_t>(context->ann.dim));
    const size_t angular_size = static_cast<size_t>(paramb.n_max_angular + 1) * NUM_OF_ABC;
    data.sum_fxyz.resize(max_atoms * angular_size);
    data.parameters.resize(context->ann.num_para);
    if (!para.prediction) {
      data.hidden.resize(static_cast<size_t>(max_training_atoms) * para.num_neurons1);
      data.direction_s.resize(max_training_atoms * angular_size);
      data.direction_q.resize(static_cast<size_t>(max_training_atoms) * para.dim);
      data.gradient_q.resize(data.direction_q.size());
      context->gradients.allocate(max_configurations, para.number_of_variables);
    }
    contexts.emplace_back(std::move(context));
  }
}

GNEP::DeviceContext::~DeviceContext() { cudaSetDevice(device_id); }

void GNEP::update_potential(const float* parameters, ANN& ann)
{
  const float* pointer = parameters;
  for (int t = 0; t < paramb.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1;
    pointer += 1; // type bias stored in ann.w1[t]
  }
  ann.c = pointer;
}

static void __global__ find_max_min(const int N, const float* g_q, float* g_s_max, float* g_s_min)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  __shared__ float s_max[1024];
  __shared__ float s_min[1024];
  s_max[tid] = -1000000.0f; // a small number
  s_min[tid] = +1000000.0f; // a large number
  const int stride = 1024;
  const int number_of_rounds = (N - 1) / stride + 1;
  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = round * stride + tid;
    if (n < N) {
      const int m = n + N * bid;
      const float q = g_q[m];
      if (q > s_max[tid]) {
        s_max[tid] = q;
      }
      if (q < s_min[tid]) {
        s_min[tid] = q;
      }
    }
  }
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (s_max[tid] < s_max[tid + offset]) {
        s_max[tid] = s_max[tid + offset];
      }
      if (s_min[tid] > s_min[tid + offset]) {
        s_min[tid] = s_min[tid + offset];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    g_s_max[bid] = max(g_s_max[bid], s_max[0]);
    g_s_min[bid] = min(g_s_min[bid], s_min[0]);
  }
}

static __global__ void apply_ann(
  const int N,
  const GNEP::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_descriptors,
  const float* __restrict__ g_q_scaler,
  float* g_pe,
  float* g_Fp,
  float* hidden)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;

  if (n1 < N) {
    const int type = g_type[n1];
    // get descriptors
    float q[MAX_DIM] = {0.0f};
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = g_descriptors[n1 + d * N] * g_q_scaler[d];
    }
    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};

    one_layer(
      annmb.dim,
      annmb.num_neurons1,
      annmb.w0[type],
      annmb.b0[type],
      annmb.w1[type],
      q,
      F,
      Fp,
      N,
      hidden ? hidden + n1 : nullptr);
    g_pe[n1] = F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[n1 + d * N] = Fp[d] * g_q_scaler[d];
    }
  }
}

static __global__ void zero_force(
  const int N, float* g_fx, float* g_fy, float* g_fz, float* g_vxx, float* g_vyy, float* g_vzz)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    g_fx[n1] = 0.0f;
    g_fy[n1] = 0.0f;
    g_fz[n1] = 0.0f;
    g_vxx[n1] = 0.0f;
    g_vyy[n1] = 0.0f;
    g_vzz[n1] = 0.0f;
  }
}

static __global__ void gpu_sum_pe_error(
  int* g_Na, int* g_Na_sum, float* g_pe, float* g_pe_ref, float* diff_gpu, float* error_gpu)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int Na = g_Na[bid];
  int N1 = g_Na_sum[bid];
  int N2 = N1 + Na;
  extern __shared__ float s_pe[];
  s_pe[tid] = 0.0f;

  for (int n = N1 + tid; n < N2; n += blockDim.x) {
    s_pe[tid] += g_pe[n];
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 32; offset >>= 1) {
    if (tid < offset) {
      s_pe[tid] += s_pe[tid + offset];
    }
    __syncthreads();
  }

  for (int offset = 32; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_pe[tid] += s_pe[tid + offset];
    }
    __syncwarp();
  }

  if (tid == 0) {
    float diff = (s_pe[0] / Na - g_pe_ref[bid]);
    diff_gpu[bid] = diff;
    error_gpu[bid] = diff * diff;
  }
}

static __global__ void gpu_sum_virial_error(
  const int N,
  const float shear_weight,
  int* g_Na,
  int* g_Na_sum,
  float* g_virial,
  float* g_virial_ref,
  float* diff_gpu,
  float* error_gpu)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int Na = g_Na[bid];
  int N1 = g_Na_sum[bid];
  int N2 = N1 + Na;
  extern __shared__ float s_virial[];
  for (int d = 0; d < 6; ++d) {
    s_virial[d * blockDim.x + tid] = 0.0f; // size of s_virial is 6 * blockDim.x
  } // sum of atomic contributions to virial tensor, respectively for xx, yy, zz, xy, yz, zx

  for (int n = N1 + tid; n < N2; n += blockDim.x) {
    for (int d = 0; d < 6; ++d) {
      s_virial[d * blockDim.x + tid] += g_virial[d * N + n];
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 32; offset >>= 1) {
    if (tid < offset) {
      for (int d = 0; d < 6; ++d) {
        s_virial[d * blockDim.x + tid] += s_virial[d * blockDim.x + tid + offset];
      }
    }
    __syncthreads();
  }

  for (int offset = 32; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int d = 0; d < 6; ++d) {
        s_virial[d * blockDim.x + tid] += s_virial[d * blockDim.x + tid + offset];
      }
    }
    __syncwarp();
  }

  if (tid == 0) {
    float error_sum = 0.0f;
    for (int d = 0; d < 6; ++d) {
      float diff = (s_virial[d * blockDim.x + 0] / Na - g_virial_ref[d * gridDim.x + bid]);
      error_sum += (d >= 3) ? (shear_weight * diff * diff) : (diff * diff);
      diff_gpu[bid * 6 + d] = (d >= 3) ? shear_weight * diff : diff;
    }
    error_gpu[bid] = error_sum;
  }
}

namespace
{
struct BatchLoss {
  int N;
  const int* Na;
  const int* batch;
  const int* type;
  const int* has_virial;
  const float* weight;
  const float* type_weight;
  const float* force;
  const float* force_ref;
  const float* diff_e;
  const float* diff_v;
  int configurations;
  int atoms;
  int virials;
  float lambda_e;
  float lambda_f;
  float lambda_v;
  float force_delta;

  __device__ float energy_factor(int c) const
  {
    const float w2 = weight[c] * weight[c];
    return diff_e[c] * w2 * 2.0f * lambda_e / configurations / Na[c];
  }

  __device__ void force_error(int i, float* error) const
  {
    float w = type_weight[type[i]];
    if (force_delta > 0.0f) {
      const float x = force_ref[i], y = force_ref[i + N], z = force_ref[i + 2 * N];
      w *= sqrt(force_delta / (force_delta + sqrt(x * x + y * y + z * z)));
    }
    for (int d = 0; d < 3; ++d) {
      const int index = i + d * N;
      error[d] = (force[index] - force_ref[index]) * (w * w);
    }
  }
};

struct Neighbors {
  const int* count;
  const int* list;
  const float* x;
  const float* y;
  const float* z;
};

// D is the directional derivative along dL/df_ij. A directed pair contributes
// +f_ij to i, -f_ij to j and the negative outer product to the virial (xx yy zz xy yz zx).
struct Pair {
  int type_pair;
  float r[3];
  float distance;
  float fn[MAX_NUM_N];
  float fnp[MAX_NUM_N];
  double direction[3];
  float df[3], dv[6];

  __device__ void load(
    int i,
    int index,
    const Neighbors& neighbors,
    const BatchLoss& loss,
    const GNEP::ParaMB& p,
    bool angular)
  {
    const int j = neighbors.list[index];
    const int a = loss.type[i], b = loss.type[j];
    type_pair = a * p.num_types + b + (angular ? p.num_c_radial : 0);
    r[0] = neighbors.x[index];
    r[1] = neighbors.y[index];
    r[2] = neighbors.z[index];
    distance = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float* cutoff = angular ? p.rc_angular : p.rc_radial;
    const float rc = (cutoff[a] + cutoff[b]) * 0.5f;
    float fc, fcp;
    find_fc_and_fcp(rc, 1.0f / rc, distance, fc, fcp);
    find_fn_and_fnp(
      angular ? p.basis_size_angular : p.basis_size_radial, 1.0f / rc, distance, fc, fcp, fn, fnp);

    const int c = loss.batch[i];
    const float w2 = loss.weight[c] * loss.weight[c];
    const float force_factor = w2 * 2.0f * loss.lambda_f / 3 / loss.atoms;
    const float virial_factor = loss.has_virial[c] && loss.virials > 0
                                  ? w2 * 2.0f * loss.lambda_v / loss.virials / loss.Na[c]
                                  : 0.0f;
    const float* v = loss.diff_v + 6 * c;
    float fi[3], fj[3];
    loss.force_error(i, fi);
    loss.force_error(j, fj);
    for (int d = 0; d < 3; ++d) {
      df[d] = force_factor * (fi[d] - fj[d]);
      dv[d] = virial_factor * v[d];
      dv[d + 3] = virial_factor * v[d + 3];
      const int prev = (d + 2) % 3;
      direction[d] =
        df[d] - double(virial_factor) * (double(v[d]) * r[d] + double(v[prev + 3]) * r[prev]);
    }
  }

  __device__ double project(const float* v) const
  {
    return direction[0] * v[0] + direction[1] * v[1] + direction[2] * v[2];
  }
};

// Accumulate Dq once per atom and radial channel, including the angular moments
// DS needed for the product rule when differentiating q_l = sum_m C_lm S_lm^2.
template <bool Angular>
static __global__ void descriptor_direction(
  BatchLoss loss,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  const float* sum_s,
  double* direction_s,
  double* direction_q)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int n = blockIdx.y;
  const int basis = (Angular ? p.basis_size_angular : p.basis_size_radial) + 1;
  double ds[NUM_OF_ABC] = {};
  double dq = 0.0;
  for (int j = 0; j < neighbors.count[i]; ++j) {
    Pair pair;
    pair.load(i, j * loss.N + i, neighbors, loss, p, Angular);
    float gn = 0.0f, gnp = 0.0f;
    for (int k = 0; k < basis; ++k) {
      const float c = ann.c[(n * basis + k) * p.num_types_sq + pair.type_pair];
      if (Angular) {
        gn += pair.fn[k] * c;
      }
      gnp += pair.fnp[k] * c;
    }
    if (Angular) {
      float s[NUM_OF_ABC], grad_s[3 * NUM_OF_ABC];
      calculate_s_i1(p.L_max, pair.distance, pair.r, gn, gnp, s, grad_s);
      for (int m = 0; m < p.L_max * (p.L_max + 2); ++m) {
        ds[m] += pair.project(grad_s + 3 * m);
      }
    } else {
      dq += gnp * pair.project(pair.r) / pair.distance;
    }
  }
  if (Angular) {
    for (int l = 1; l <= p.L_max; ++l) {
      const int d = p.n_max_radial + 1 + (l - 1) * (p.n_max_angular + 1) + n;
      dq = 0.0;
      for (int m = l * l - 1; m < l * (l + 2); ++m) {
        const int index = (n * NUM_OF_ABC + m) * loss.N + i;
        direction_s[index] = ds[m];
        dq += (m == l * l - 1 ? 2.0 : 4.0) * C3B[m] * sum_s[index] * ds[m];
      }
      direction_q[d * loss.N + i] = dq;
    }
  } else {
    direction_q[n * loss.N + i] = dq;
  }
}

// Differentiate (dL/dE) E + D E for the input weights and descriptors.
// The descriptor Hessian is only needed through its product with Dq.
static __global__ void ann_gradient(
  BatchLoss loss,
  GNEP::ANN ann,
  const int* radial_count,
  const float* descriptors,
  const float* scaler,
  const float* hidden,
  const float* Fp,
  const double* direction_q,
  double* gradient_q,
  double* grad_sum)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int t = loss.type[i];
  const int c = loss.batch[i];
  const int b0 = ann.dim * ann.num_neurons1;
  const int w1 = b0 + ann.num_neurons1;
  double* grad = grad_sum + c * ann.num_para + t * (w1 + ann.num_neurons1 + 1);
  const float de = loss.energy_factor(c);
  double hessian_product[MAX_DIM] = {};
  for (int j = 0; j < ann.num_neurons1; ++j) {
    const float x = hidden[j * loss.N + i];
    const float deriv = 1.0f - x * x;
    const float delta = ann.w1[t][j] * deriv;
    const float* w = ann.w0[t] + j * ann.dim;
    const float curvature = ann.w1[t][j] * (-2.0f * x * deriv);
    double ddelta = 0.0;
    for (int d = 0; d < ann.dim; ++d) {
      const double dq = direction_q[d * loss.N + i] * scaler[d];
      ddelta += (curvature * w[d]) * dq;
    }
    for (int d = 0; d < ann.dim; ++d) {
      const int index = d * loss.N + i;
      const float q = descriptors[index] * scaler[d];
      // Keep the original energy derivative delta*q before applying the loss weight.
      const float energy_gradient = de * (delta * q);
      hessian_product[d] += w[d] * ddelta;
      atomicAdd(
        grad + j * ann.dim + d,
        energy_gradient + ddelta * q + delta * (direction_q[index] * scaler[d]));
    }
    // Atoms without pairs have no output-layer contribution in the pair kernel.
    if (radial_count[i] == 0) {
      atomicAdd(grad + b0 + j, -de * delta);
      atomicAdd(grad + w1 + j, de * x);
    }
  }
  atomicAdd(grad + w1 + ann.num_neurons1, -double(de));
  for (int d = 0; d < ann.dim; ++d) {
    const int index = d * loss.N + i;
    gradient_q[index] = de * Fp[index] + scaler[d] * hessian_product[d];
  }
}

// Keep the per-pair reduction of w1 and b0, adding the energy term once on
// the first radial pair. Reassociating these sums can amplify Adam roundoff.
template <bool Angular>
static __device__ __forceinline__ void accumulate_output_gradient(
  int i,
  int j,
  int basis,
  const Pair& pair,
  const BatchLoss& loss,
  const GNEP::ParaMB& p,
  const GNEP::ANN& ann,
  const float* sum_s,
  const float* scaler,
  const float* hidden,
  double* grad_sum)
{
  float feat[3][Angular ? MAX_DIM_ANGULAR : MAX_NUM_N];
  const int n_max = Angular ? p.n_max_angular : p.n_max_radial;
  for (int n = 0; n <= n_max; ++n) {
    float gn = 0.0f, gnp = 0.0f;
    for (int k = 0; k < basis; ++k) {
      const float ck = ann.c[(n * basis + k) * p.num_types_sq + pair.type_pair];
      gn += pair.fn[k] * ck;
      gnp += pair.fnp[k] * ck;
    }
    if (Angular) {
      accumulate_dfe(
        loss.N,
        p.L_max,
        n,
        n_max + 1,
        pair.distance,
        pair.r,
        gn,
        gnp,
        sum_s + i,
        feat[0] + n,
        feat[1] + n,
        feat[2] + n);
    } else {
      for (int d = 0; d < 3; ++d) {
        feat[d][n] = gnp * ((1.0f / pair.distance) * pair.r[d]);
      }
    }
  }
  const int t = loss.type[i], c = loss.batch[i];
  const float de = loss.energy_factor(c);
  const int b0 = ann.dim * ann.num_neurons1;
  const int w1 = b0 + ann.num_neurons1;
  double* net = grad_sum + c * ann.num_para + t * (w1 + ann.num_neurons1 + 1);
  for (int h = 0; h < ann.num_neurons1; ++h) {
    const float x = hidden[h * loss.N + i];
    const float deriv = 1.0f - x * x;
    const float curvature = ann.w1[t][h] * (-2.0f * x * deriv);
    float f[2][3] = {}, v[2][6] = {};
    for (int m = 0; m < (Angular ? p.dim_angular : n_max + 1); ++m) {
      const int d = m + (Angular ? p.n_max_radial + 1 : 0);
      const float w = ann.w0[t][h * ann.dim + d];
      const float ep[2] = {-curvature * w, deriv * w};
      for (int b = 0; b < 2; ++b) {
        for (int a = 0; a < 3; ++a) {
          f[b][a] += feat[a][m] * scaler[d] * ep[b];
          v[b][a] += feat[a][m] * pair.r[a] * scaler[d] * ep[b];
          v[b][a + 3] += feat[(a + 1) % 3][m] * pair.r[a] * scaler[d] * ep[b];
        }
      }
    }
    for (int b = 0; b < 2; ++b) {
      float value = f[b][0] * pair.df[0] + f[b][1] * pair.df[1] + f[b][2] * pair.df[2];
      if (!Angular && j == 0) {
        value += (b ? x : -ann.w1[t][h] * deriv) * de;
      }
      value -= v[b][0] * pair.dv[0] + v[b][1] * pair.dv[1] + v[b][2] * pair.dv[2] +
               v[b][3] * pair.dv[3] + v[b][4] * pair.dv[4] + v[b][5] * pair.dv[5];
      atomicAdd(net + (b ? w1 : b0) + h, value);
    }
  }
}

// Backpropagate through q and Dq. The angular product rule contains both
// S * D(dS/dc) and DS * (dS/dc), including contributions from other neighbors.
template <bool Angular>
static __global__ void coefficient_gradient(
  BatchLoss loss,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  const float* sum_s,
  const double* direction_s,
  const double* gradient_q,
  const float* scaler,
  const float* hidden,
  const float* Fp,
  double* grad_sum)
{
  // Keep the neighbor index out of grid.y, which is limited to 65535.
  const int atom_blocks = (loss.N - 1) / blockDim.x + 1;
  const int i = (blockIdx.x % atom_blocks) * blockDim.x + threadIdx.x;
  const int j = blockIdx.x / atom_blocks;
  if (i >= loss.N || j >= neighbors.count[i]) {
    return;
  }
  Pair pair;
  pair.load(i, j * loss.N + i, neighbors, loss, p, Angular);
  const int basis = (Angular ? p.basis_size_angular : p.basis_size_radial) + 1;
  double* grad = grad_sum + loss.batch[i] * ann.num_para + ann.num_ann + pair.type_pair;
  accumulate_output_gradient<Angular>(
    i, j, basis, pair, loss, p, ann, sum_s, scaler, hidden, grad_sum);
  if (Angular) {
    for (int k = 0; k < basis; ++k) {
      float s[NUM_OF_ABC], grad_s[3 * NUM_OF_ABC];
      calculate_s_i1(p.L_max, pair.distance, pair.r, pair.fn[k], pair.fnp[k], s, grad_s);
      for (int n = 0; n <= p.n_max_angular; ++n) {
        double dc = 0.0;
        for (int l = 1; l <= p.L_max; ++l) {
          const int d = p.n_max_radial + 1 + (l - 1) * (p.n_max_angular + 1) + n;
          const int index = d * loss.N + i;
          double qc = 0.0, dqc = 0.0;
          for (int m = l * l - 1; m < l * (l + 2); ++m) {
            const int a = (n * NUM_OF_ABC + m) * loss.N + i;
            const double factor = (m == l * l - 1 ? 2.0 : 4.0) * C3B[m];
            qc += factor * sum_s[a] * s[m];
            dqc += factor * (sum_s[a] * pair.project(grad_s + 3 * m) + direction_s[a] * s[m]);
          }
          dc += gradient_q[index] * qc + Fp[index] * dqc;
        }
        atomicAdd(grad + (n * basis + k) * p.num_types_sq, dc);
      }
    }
  } else {
    const double dr = pair.project(pair.r) / pair.distance;
    for (int n = 0; n <= p.n_max_radial; ++n) {
      const int index = n * loss.N + i;
      for (int k = 0; k < basis; ++k) {
        const double dc = gradient_q[index] * pair.fn[k] + Fp[index] * dr * pair.fnp[k];
        atomicAdd(grad + (n * basis + k) * p.num_types_sq, dc);
      }
    }
  }
}
} // namespace

static __global__ void find_force_radial(
  const int N,
  const int* g_NN,
  const int* g_NL,
  const GNEP::ParaMB paramb,
  const GNEP::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  const float* __restrict__ g_Fp,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int neighbor_number = g_NN[n1];
    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;
    int t1 = g_type[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float fc12, fcp12;
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      float f12[3] = {0.0f};
      float tmp_xyz[3] = {d12inv * r12[0], d12inv * r12[1], d12inv * r12[2]};

      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        float fp_xyz = g_Fp[n1 + n * N] * gnp12;
        f12[0] += fp_xyz * tmp_xyz[0];
        f12[1] += fp_xyz * tmp_xyz[1];
        f12[2] += fp_xyz * tmp_xyz[2];
      }

      atomicAdd(&g_fx[n1], f12[0]);
      atomicAdd(&g_fy[n1], f12[1]);
      atomicAdd(&g_fz[n1], f12[2]);
      atomicAdd(&g_fx[n2], -f12[0]);
      atomicAdd(&g_fy[n2], -f12[1]);
      atomicAdd(&g_fz[n2], -f12[2]);

      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
    }

    g_virial[n1] += s_virial_xx;
    g_virial[n1 + N] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] = s_virial_xy;
    g_virial[n1 + N * 4] = s_virial_yz;
    g_virial[n1 + N * 5] = s_virial_zx;
  }
}

static __global__ void find_force_angular(
  const bool requires_grad,
  const int N,
  const int* g_NN,
  const int* g_NL,
  const GNEP::ParaMB paramb,
  const GNEP::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  const float* __restrict__ g_Fp,
  const float* __restrict__ g_sum_fxyz,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {

    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_Fp[(paramb.n_max_radial + 1 + d) * N + n1];
    }
    int neighbor_number = g_NN[n1];
    int t1 = g_type[n1];
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float f12[3] = {0.0f};

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = (n * (paramb.basis_size_angular + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2 + paramb.num_c_radial;
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        accumulate_f12(
          N,
          requires_grad,
          paramb.L_max,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          &g_sum_fxyz[n1],
          f12);
      } // end of loop over n_max_ang

      atomicAdd(&g_fx[n1], f12[0]);
      atomicAdd(&g_fy[n1], f12[1]);
      atomicAdd(&g_fz[n1], f12[2]);
      atomicAdd(&g_fx[n2], -f12[0]);
      atomicAdd(&g_fy[n2], -f12[1]);
      atomicAdd(&g_fz[n2], -f12[2]);

      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
    } // end of loop over neighbors
    g_virial[n1] += s_virial_xx;
    g_virial[n1 + N] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] += s_virial_xy;
    g_virial[n1 + N * 4] += s_virial_yz;
    g_virial[n1 + N * 5] += s_virial_zx;
  }
}

static __global__ void find_force_ZBL(
  const int N,
  const GNEP::ParaMB paramb,
  const GNEP::ZBL zbl,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial,
  float* g_pe)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    float s_pe = 0.0f;
    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1]; // starting from 1
    float pow_zi = pow(float(zi), 0.23f);
    int neighbor_number = g_NN[n1];
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f, fp;
      int type2 = g_type[n2];
      int zj = zbl.atomic_numbers[type2]; // starting from 1
      float a_inv = (pow_zi + pow(float(zj), 0.23f)) * 2.134563f;
      float zizj = K_C_SP * zi * zj;
      if (zbl.flexibled) {
        int t1, t2;
        if (type1 < type2) {
          t1 = type1;
          t2 = type2;
        } else {
          t1 = type2;
          t2 = type1;
        }
        int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
        float ZBL_para[10];
        for (int i = 0; i < 10; ++i) {
          ZBL_para[i] = zbl.para[10 * zbl_index + i];
        }
        find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
      } else {
        float rc_inner = zbl.rc_inner;
        float rc_outer = zbl.rc_outer;
        if (paramb.use_typewise_cutoff_zbl) {
          // zi and zj start from 1, so need to minus 1 here
          rc_outer = min(
            (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
            rc_outer);
          rc_inner = 0.0f;
        }
        find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
      }
      float f2 = fp * d12inv * 0.5f;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};

      atomicAdd(&g_fx[n1], f12[0]);
      atomicAdd(&g_fy[n1], f12[1]);
      atomicAdd(&g_fz[n1], f12[2]);
      atomicAdd(&g_fx[n2], -f12[0]);
      atomicAdd(&g_fy[n2], -f12[1]);
      atomicAdd(&g_fz[n2], -f12[2]);
      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
      s_pe += f * 0.5f;
    }
    g_virial[n1 + N * 0] += s_virial_xx;
    g_virial[n1 + N * 1] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] += s_virial_xy;
    g_virial[n1 + N * 4] += s_virial_yz;
    g_virial[n1 + N * 5] += s_virial_zx;
    g_pe[n1] += s_pe;
  }
}

void GNEP::find_force(
  Parameters& para,
  const float* parameters,
  bool require_grad,
  std::vector<Dataset>& dataset,
  bool calculate_q_scaler,
  bool calculate_neighbor,
  int device_begin,
  int device_count,
  int global_num_configurations,
  int global_num_atoms,
  int global_virial_components)
{

  for (int device_id = device_begin; device_id < device_begin + device_count; ++device_id) {
    CHECK(cudaSetDevice(device_id));
    contexts[device_id]->data.parameters.copy_from_host(parameters);
    update_potential(contexts[device_id]->data.parameters.data(), contexts[device_id]->ann);
    if (require_grad) {
      contexts[device_id]->gradients.grad_sum.fill(0.0);
    }
  }

  for (int device_id = device_begin; device_id < device_begin + device_count; ++device_id) {
    CHECK(cudaSetDevice(device_id));
    const int block_size = 32;
    const int grid_size = (dataset[device_id].N - 1) / block_size + 1;

    if (calculate_neighbor) {
      gpu_find_neighbor_list<<<dataset[device_id].Nc, 256>>>(
        paramb,
        dataset[device_id].N,
        dataset[device_id].Na.data(),
        dataset[device_id].Na_sum.data(),
        dataset[device_id].type.data(),
        dataset[device_id].box.data(),
        dataset[device_id].box_original.data(),
        dataset[device_id].num_cell.data(),
        dataset[device_id].r.data(),
        dataset[device_id].r.data() + dataset[device_id].N,
        dataset[device_id].r.data() + dataset[device_id].N * 2,
        contexts[device_id]->data.NN_radial.data(),
        contexts[device_id]->data.NL_radial.data(),
        contexts[device_id]->data.NN_angular.data(),
        contexts[device_id]->data.NL_angular.data(),
        contexts[device_id]->data.x12_radial.data(),
        contexts[device_id]->data.y12_radial.data(),
        contexts[device_id]->data.z12_radial.data(),
        contexts[device_id]->data.x12_angular.data(),
        contexts[device_id]->data.y12_angular.data(),
        contexts[device_id]->data.z12_angular.data());
      GPU_CHECK_KERNEL
    }

    find_descriptors_radial<<<grid_size, block_size>>>(
      dataset[device_id].N,
      dataset[device_id].max_NN_radial,
      contexts[device_id]->data.NN_radial.data(),
      contexts[device_id]->data.NL_radial.data(),
      paramb,
      contexts[device_id]->ann,
      dataset[device_id].type.data(),
      contexts[device_id]->data.x12_radial.data(),
      contexts[device_id]->data.y12_radial.data(),
      contexts[device_id]->data.z12_radial.data(),
      contexts[device_id]->data.descriptors.data());
    GPU_CHECK_KERNEL

    find_descriptors_angular<<<grid_size, block_size>>>(
      dataset[device_id].N,
      contexts[device_id]->data.NN_angular.data(),
      contexts[device_id]->data.NL_angular.data(),
      paramb,
      contexts[device_id]->ann,
      dataset[device_id].type.data(),
      contexts[device_id]->data.x12_angular.data(),
      contexts[device_id]->data.y12_angular.data(),
      contexts[device_id]->data.z12_angular.data(),
      contexts[device_id]->data.descriptors.data(),
      contexts[device_id]->data.sum_fxyz.data());
    GPU_CHECK_KERNEL

    if (para.prediction == 1 && para.output_descriptor >= 1) {
      FILE* fid_descriptor = my_fopen("descriptor.out", "a");
      std::vector<float> descriptor_cpu(contexts[device_id]->data.descriptors.size());
      contexts[device_id]->data.descriptors.copy_to_host(descriptor_cpu.data());
      for (int nc = 0; nc < dataset[device_id].Nc; ++nc) {
        float q_structure[MAX_DIM] = {0.0f};
        for (int na = 0; na < dataset[device_id].Na_cpu[nc]; ++na) {
          int n = dataset[device_id].Na_sum_cpu[nc] + na;
          for (int d = 0; d < contexts[device_id]->ann.dim; ++d) {
            float q = descriptor_cpu[n + d * dataset[device_id].N] * para.q_scaler_cpu[d];
            q_structure[d] += q;
            if (para.output_descriptor == 2) {
              fprintf(fid_descriptor, "%g ", q);
            }
          }
          if (para.output_descriptor == 2) {
            fprintf(fid_descriptor, "\n");
          }
        }
        if (para.output_descriptor == 1) {
          for (int d = 0; d < contexts[device_id]->ann.dim; ++d) {
            fprintf(fid_descriptor, "%g ", q_structure[d] / dataset[device_id].Na_cpu[nc]);
          }
        }
        if (para.output_descriptor == 1) {
          fprintf(fid_descriptor, "\n");
        }
      }
      fclose(fid_descriptor);
    }

    if (calculate_q_scaler) {
      find_max_min<<<contexts[device_id]->ann.dim, 1024>>>(
        dataset[device_id].N,
        contexts[device_id]->data.descriptors.data(),
        para.s_max_gpu(device_id).data(),
        para.s_min_gpu(device_id).data());
      GPU_CHECK_KERNEL
      // The initialization pass only collects extrema. Scaling requires all batches and devices.
      continue;
    }

    zero_force<<<grid_size, block_size>>>(
      dataset[device_id].N,
      dataset[device_id].force.data(),
      dataset[device_id].force.data() + dataset[device_id].N,
      dataset[device_id].force.data() + dataset[device_id].N * 2,
      dataset[device_id].virial.data(),
      dataset[device_id].virial.data() + dataset[device_id].N,
      dataset[device_id].virial.data() + dataset[device_id].N * 2);
    GPU_CHECK_KERNEL

    GNEP_Data& data = contexts[device_id]->data;
    const ANN& ann = contexts[device_id]->ann;
    Dataset& shard = dataset[device_id];
    apply_ann<<<grid_size, block_size>>>(
      shard.N,
      ann,
      shard.type.data(),
      data.descriptors.data(),
      para.q_scaler_gpu(device_id).data(),
      shard.energy.data(),
      data.Fp.data(),
      require_grad ? data.hidden.data() : nullptr);
    GPU_CHECK_KERNEL
    find_force_radial<<<grid_size, block_size>>>(
      dataset[device_id].N,
      contexts[device_id]->data.NN_radial.data(),
      contexts[device_id]->data.NL_radial.data(),
      paramb,
      contexts[device_id]->ann,
      dataset[device_id].type.data(),
      contexts[device_id]->data.x12_radial.data(),
      contexts[device_id]->data.y12_radial.data(),
      contexts[device_id]->data.z12_radial.data(),
      contexts[device_id]->data.Fp.data(),
      dataset[device_id].force.data(),
      dataset[device_id].force.data() + dataset[device_id].N,
      dataset[device_id].force.data() + dataset[device_id].N * 2,
      dataset[device_id].virial.data());
    GPU_CHECK_KERNEL

    find_force_angular<<<grid_size, block_size>>>(
      require_grad,
      dataset[device_id].N,
      contexts[device_id]->data.NN_angular.data(),
      contexts[device_id]->data.NL_angular.data(),
      paramb,
      contexts[device_id]->ann,
      dataset[device_id].type.data(),
      contexts[device_id]->data.x12_angular.data(),
      contexts[device_id]->data.y12_angular.data(),
      contexts[device_id]->data.z12_angular.data(),
      contexts[device_id]->data.Fp.data(),
      contexts[device_id]->data.sum_fxyz.data(),
      dataset[device_id].force.data(),
      dataset[device_id].force.data() + dataset[device_id].N,
      dataset[device_id].force.data() + dataset[device_id].N * 2,
      dataset[device_id].virial.data());
    GPU_CHECK_KERNEL

    if (zbl.enabled) {
      find_force_ZBL<<<grid_size, block_size>>>(
        dataset[device_id].N,
        paramb,
        zbl,
        contexts[device_id]->data.NN_angular.data(),
        contexts[device_id]->data.NL_angular.data(),
        dataset[device_id].type.data(),
        contexts[device_id]->data.x12_angular.data(),
        contexts[device_id]->data.y12_angular.data(),
        contexts[device_id]->data.z12_angular.data(),
        dataset[device_id].force.data(),
        dataset[device_id].force.data() + dataset[device_id].N,
        dataset[device_id].force.data() + dataset[device_id].N * 2,
        dataset[device_id].virial.data(),
        dataset[device_id].energy.data());
      GPU_CHECK_KERNEL
    }

    gpu_sum_pe_error<<<dataset[device_id].Nc, 256, sizeof(float) * 256>>>(
      dataset[device_id].Na.data(),
      dataset[device_id].Na_sum.data(),
      dataset[device_id].energy.data(),
      dataset[device_id].energy_ref_gpu.data(),
      dataset[device_id].diff_gpu_e.data(),
      dataset[device_id].error_gpu.data());
    CHECK(cudaMemcpy(
      dataset[device_id].error_cpu_e.data(),
      dataset[device_id].error_gpu.data(),
      dataset[device_id].Nc * sizeof(float),
      cudaMemcpyDeviceToHost));

    float shear_weight = require_grad ? para.lambda_shear * para.lambda_shear : 1.0f;
    gpu_sum_virial_error<<<dataset[device_id].Nc, 256, sizeof(float) * 256 * 6>>>(
      dataset[device_id].N,
      shear_weight,
      dataset[device_id].Na.data(),
      dataset[device_id].Na_sum.data(),
      dataset[device_id].virial.data(),
      dataset[device_id].virial_ref_gpu.data(),
      dataset[device_id].diff_gpu_v.data(),
      dataset[device_id].error_gpu.data());
    CHECK(cudaMemcpy(
      dataset[device_id].error_cpu_v.data(),
      dataset[device_id].error_gpu.data(),
      dataset[device_id].Nc * sizeof(float),
      cudaMemcpyDeviceToHost));
    if (require_grad) {
      const BatchLoss loss = {
        shard.N,
        shard.Na.data(),
        shard.batch_idx.data(),
        shard.type.data(),
        shard.has_virial_gpu.data(),
        shard.weight_gpu.data(),
        shard.type_weight_gpu.data(),
        shard.force.data(),
        shard.force_ref_gpu.data(),
        shard.diff_gpu_e.data(),
        shard.diff_gpu_v.data(),
        global_num_configurations,
        global_num_atoms,
        global_virial_components,
        para.lambda_e,
        para.lambda_f,
        para.lambda_v,
        para.force_delta};
      const Neighbors radial = {
        data.NN_radial.data(),
        data.NL_radial.data(),
        data.x12_radial.data(),
        data.y12_radial.data(),
        data.z12_radial.data()};
      const Neighbors angular = {
        data.NN_angular.data(),
        data.NL_angular.data(),
        data.x12_angular.data(),
        data.y12_angular.data(),
        data.z12_angular.data()};
      double* grad = contexts[device_id]->gradients.grad_sum.data();
      descriptor_direction<false><<<dim3(grid_size, paramb.n_max_radial + 1), block_size>>>(
        loss, radial, paramb, ann, nullptr, nullptr, data.direction_q.data());
      GPU_CHECK_KERNEL
      if (paramb.L_max > 0) {
        descriptor_direction<true><<<dim3(grid_size, paramb.n_max_angular + 1), block_size>>>(
          loss,
          angular,
          paramb,
          ann,
          data.sum_fxyz.data(),
          data.direction_s.data(),
          data.direction_q.data());
        GPU_CHECK_KERNEL
      }
      ann_gradient<<<grid_size, block_size>>>(
        loss,
        ann,
        radial.count,
        data.descriptors.data(),
        para.q_scaler_gpu(device_id).data(),
        data.hidden.data(),
        data.Fp.data(),
        data.direction_q.data(),
        data.gradient_q.data(),
        grad);
      GPU_CHECK_KERNEL
      if (shard.max_NN_radial > 0) {
        coefficient_gradient<false><<<grid_size * shard.max_NN_radial, block_size>>>(
          loss,
          radial,
          paramb,
          ann,
          nullptr,
          nullptr,
          data.gradient_q.data(),
          para.q_scaler_gpu(device_id).data(),
          data.hidden.data(),
          data.Fp.data(),
          grad);
        GPU_CHECK_KERNEL
      }
      if (paramb.L_max > 0 && shard.max_NN_angular > 0) {
        coefficient_gradient<true><<<grid_size * shard.max_NN_angular, block_size>>>(
          loss,
          angular,
          paramb,
          ann,
          data.sum_fxyz.data(),
          data.direction_s.data(),
          data.gradient_q.data(),
          para.q_scaler_gpu(device_id).data(),
          data.hidden.data(),
          data.Fp.data(),
          grad);
        GPU_CHECK_KERNEL
      }
    }
  }
}
