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
  const int* __restrict__ ids,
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
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int c = ids[n1];
    const int N1 = Na_sum[c];
    const int N2 = N1 + Na[c];
    const float* __restrict__ box = g_box + 18 * c;
    const float* __restrict__ box_original = g_box_original + 9 * c;
    const int* __restrict__ num_cell = g_num_cell + 3 * c;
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

template <bool Split>
static __global__ void find_descriptors_radial(
  const int N,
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
    for (int i1 = Split ? blockIdx.z : 0; i1 < neighbor_number; i1 += Split ? gridDim.z : 1) {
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
      for (int n = blockIdx.y; n <= paramb.n_max_radial; n += gridDim.y) {
        float gn12 = 0.0f;
#pragma unroll 4
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gn12 += fn12[k] * annmb.c[c_index];
        }
        if (Split) {
          g_descriptors[(size_t(i1) * (paramb.n_max_radial + 1) + n) * N + n1] = gn12;
        } else {
          q[n] += gn12;
        }
      }
    }
    if (!Split) {
      for (int n = blockIdx.y; n <= paramb.n_max_radial; n += gridDim.y) {
        g_descriptors[n1 + n * N] = q[n];
      }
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
    const int n = blockIdx.y;
    float s[NUM_OF_ABC] = {0.0};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = n1 + N * i1;
      int n2 = g_NL[index];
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
    float q[MAX_L_GNEP];
    find_q(paramb.L_max, s, q);
    for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
      g_sum_fxyz[(n * NUM_OF_ABC + abc) * N + n1] = s[abc];
    }
    for (int l = 0; l < paramb.L_max; ++l) {
      int ln = l * (paramb.n_max_angular + 1) + n;
      g_descriptors[n1 + ((paramb.n_max_radial + 1) + ln) * N] = q[l];
    }
  }
}

void GNEPNeighbors::resize(size_t atoms, size_t radial, size_t angular)
{
  NN_radial.resize(atoms);
  NN_angular.resize(atoms);
  NL_radial.resize(radial);
  NL_angular.resize(angular);
  x12_radial.resize(radial);
  y12_radial.resize(radial);
  z12_radial.resize(radial);
  x12_angular.resize(angular);
  y12_angular.resize(angular);
  z12_angular.resize(angular);
}

constexpr int pair_block_size = 32;

// Limit replicated gradients to 4 MiB per device, keeping one row per configuration.
static int gradient_row_limit(int variables)
{
  constexpr int elements = (4 * 1024 * 1024) / sizeof(double);
  return std::min(128, elements / variables);
}

GNEP::GNEP(
  Parameters& para,
  const std::vector<GNEPDeviceCapacity>& capacities,
  const float* training_parameters)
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
    data.force_sum.resize(static_cast<size_t>(max_atoms) * 3);
    data.neighbors.resize(max_atoms, max_radial_pairs, max_angular_pairs);
    data.descriptors.resize(static_cast<size_t>(max_atoms) * static_cast<size_t>(context->ann.dim));
    data.Fp.resize(static_cast<size_t>(max_atoms) * static_cast<size_t>(context->ann.dim));
    const size_t angular_size = static_cast<size_t>(paramb.n_max_angular + 1) * NUM_OF_ABC;
    data.sum_fxyz.resize(max_atoms * angular_size);
    // The optimizer owns the training parameters on device zero for the model lifetime.
    if (device_id == 0 && training_parameters) {
      update_potential(training_parameters, context->ann);
    } else {
      data.parameters.resize(context->ann.num_para);
      update_potential(data.parameters.data(), context->ann);
    }
    data.hidden.resize(static_cast<size_t>(max_atoms) * para.num_neurons1);
    if (!para.prediction) {
      data.hidden_delta.resize(static_cast<size_t>(max_training_atoms) * para.num_neurons1);
      data.direction_s.resize(max_training_atoms * angular_size);
      data.direction_q.resize(static_cast<size_t>(max_training_atoms) * para.dim);
      data.gradient_q.resize(data.direction_q.size());
      int rows = max_configurations;
      const int limit = gradient_row_limit(para.number_of_variables);
      if (rows < limit) {
        rows = std::min(limit, rows * pair_block_size);
      }
      context->gradients.allocate(rows, para.number_of_variables);
      size_t available, total;
      CHECK(gpuMemGetInfo(&available, &total));
      // Leave room for prediction datasets and other device allocations.
      data.cache_bytes = available / 8;
      gpuDeviceProp prop;
      CHECK(gpuGetDeviceProperties(&prop, device_id));
      data.sm_count = prop.multiProcessorCount;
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

static __global__ void apply_hidden(
  int N,
  GNEP::ANN ann,
  const int* type,
  const float* descriptors,
  const float* scaler,
  float* hidden)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= N) {
    return;
  }
  const int t = type[i];
  const int j = blockIdx.y;
  const float* w = ann.w0[t] + j * ann.dim;
  float value = 0.0f;
  for (int d = 0; d < ann.dim; ++d) {
    value += w[d] * (descriptors[i + d * N] * scaler[d]);
  }
  hidden[i + j * N] = tanh(value - ann.b0[t][j]);
}

static __global__ void apply_output(
  int N,
  GNEP::ANN ann,
  const int* type,
  const float* hidden,
  const float* scaler,
  float* energy,
  float* Fp)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= N) {
    return;
  }
  const int t = type[i];
  const int d = blockIdx.y;
  float sum = 0.0f;
  for (int j = 0; j < ann.num_neurons1; ++j) {
    const float x = hidden[i + j * N];
    const float y = d == ann.dim ? x : (1.0f - x * x) * ann.w0[t][j * ann.dim + d];
    sum += ann.w1[t][j] * y;
  }
  if (d == ann.dim) {
    energy[i] = sum - ann.w1[t][ann.num_neurons1];
  } else {
    Fp[i + d * N] = sum * scaler[d];
  }
}

static __global__ void zero_force(
  const int N,
  GNEPForceSum* g_fx,
  GNEPForceSum* g_fy,
  GNEPForceSum* g_fz,
  float* g_vxx,
  float* g_vyy,
  float* g_vzz)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    g_fx[n1] = {};
    g_fy[n1] = {};
    g_fz[n1] = {};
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
    bool angular,
    bool need_basis = true)
  {
    const int j = neighbors.list[index];
    const int a = loss.type[i], b = loss.type[j];
    type_pair = a * p.num_types + b + (angular ? p.num_c_radial : 0);
    r[0] = neighbors.x[index];
    r[1] = neighbors.y[index];
    r[2] = neighbors.z[index];
    distance = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (need_basis) {
      const float* cutoff = angular ? p.rc_angular : p.rc_radial;
      const float rc = (cutoff[a] + cutoff[b]) * 0.5f;
      float fc, fcp;
      find_fc_and_fcp(rc, 1.0f / rc, distance, fc, fcp);
      find_fn_and_fnp(
        angular ? p.basis_size_angular : p.basis_size_radial,
        1.0f / rc,
        distance,
        fc,
        fcp,
        fn,
        fnp);
    }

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

// Pair-specific basis sums have the same lifetime as the current backward pass.
struct AngularTerms {
  float* value;
  float* derivative;
};

// Each (atom, channel, order) has a separate sum. Keep neighbors and modes in order.
template <int L, bool Reuse>
static __device__ __forceinline__ void angular_direction_order(
  BatchLoss loss,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  const float* sum_s,
  double* direction_s,
  double* direction_q,
  AngularTerms terms)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int n = blockIdx.y;
  const int basis = p.basis_size_angular + 1;
  constexpr int start = L * L - 1;
  double ds[2 * L + 1] = {};
  for (int j = 0; j < neighbors.count[i]; ++j) {
    Pair pair;
    pair.load(i, j * loss.N + i, neighbors, loss, p, true, !Reuse);
    float gn = 0.0f, gnp = 0.0f;
    if (Reuse) {
      const size_t pos = (size_t(j) * (p.n_max_angular + 1) + n) * loss.N + i;
      gn = terms.value[pos];
      gnp = terms.derivative[pos];
    } else {
      for (int k = 0; k < basis; ++k) {
        const float c = ann.c[(n * basis + k) * p.num_types_sq + pair.type_pair];
        gn += pair.fn[k] * c;
        gnp += pair.fnp[k] * c;
      }
    }
    float s[NUM_OF_ABC], grad_s[3 * NUM_OF_ABC];
    const float inv = 1.0f / pair.distance;
    const float unit[3] = {pair.r[0] * inv, pair.r[1] * inv, pair.r[2] * inv};
    calculate_s_i1_one<L>(inv, gn, gnp, unit, s, grad_s);
#pragma unroll
    for (int m = 0; m <= 2 * L; ++m) {
      ds[m] += pair.project(grad_s + 3 * (start + m));
    }
  }
  const int d = p.n_max_radial + 1 + (L - 1) * (p.n_max_angular + 1) + n;
  double dq = 0.0;
#pragma unroll
  for (int m = 0; m <= 2 * L; ++m) {
    const int index = (n * NUM_OF_ABC + start + m) * loss.N + i;
    direction_s[index] = ds[m];
    dq += (m == 0 ? 2.0 : 4.0) * C3B[start + m] * sum_s[index] * ds[m];
  }
  direction_q[d * loss.N + i] = dq;
}

template <bool Reuse>
static __global__ void angular_direction(
  BatchLoss loss,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  const float* sum_s,
  double* direction_s,
  double* direction_q,
  AngularTerms terms)
{
  static_assert(MAX_L_GNEP == 8, "Update angular direction dispatch for new orders.");
  switch (blockIdx.z) {
    case 0:
      return angular_direction_order<1, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 1:
      return angular_direction_order<2, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 2:
      return angular_direction_order<3, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 3:
      return angular_direction_order<4, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 4:
      return angular_direction_order<5, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 5:
      return angular_direction_order<6, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 6:
      return angular_direction_order<7, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
    case 7:
      return angular_direction_order<8, Reuse>(
        loss, neighbors, p, ann, sum_s, direction_s, direction_q, terms);
  }
}

static __global__ void radial_direction(
  BatchLoss loss,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  double* terms,
  double* direction_q)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int n = blockIdx.y;
  const int basis = p.basis_size_radial + 1;
  double dq = 0.0;
  for (int j = blockIdx.z; j < neighbors.count[i]; j += gridDim.z) {
    Pair pair;
    pair.load(i, j * loss.N + i, neighbors, loss, p, false);
    float gnp = 0.0f;
    for (int k = 0; k < basis; ++k) {
      const float c = ann.c[(n * basis + k) * p.num_types_sq + pair.type_pair];
      gnp += pair.fnp[k] * c;
    }
    const double term = gnp * pair.project(pair.r) / pair.distance;
    if (gridDim.z > 1) {
      terms[(j * gridDim.y + n) * loss.N + i] = term;
    } else {
      dq += term;
    }
  }
  if (gridDim.z == 1) {
    direction_q[n * loss.N + i] = dq;
  }
}

template <typename T>
static __global__ void sum_radial_terms(int N, const int* count, const T* terms, T* result)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) {
    return;
  }
  const int index = blockIdx.y * N + i;
  T sum = 0.0;
  for (int j = 0; j < count[i]; ++j) {
    sum += terms[size_t(j) * gridDim.y * N + index];
  }
  result[index] = sum;
}

// Spread atomic additions to the same parameter across independent copies.
struct GradientBuffer {
  double* data;
  int pitch;
  int mask;

  __device__ double* copy(int index) const { return data + (index & mask) * pitch; }
};

// Differentiate (dL/dE) E + D E for the input weights and descriptors.
// The descriptor Hessian is only needed through its product with Dq.
static __global__ void ann_gradient(
  BatchLoss loss,
  GNEP::ANN ann,
  const int* radial_count,
  const float* descriptors,
  const float* scaler,
  const float* hidden,
  const double* direction_q,
  GradientBuffer gradients,
  double* hidden_delta)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int t = loss.type[i];
  const int c = loss.batch[i];
  const int b0 = ann.dim * ann.num_neurons1;
  const int w1 = b0 + ann.num_neurons1;
  double* grad = gradients.copy(threadIdx.x) + c * ann.num_para + t * (w1 + ann.num_neurons1 + 1);
  const float de = loss.energy_factor(c);
  const int j = blockIdx.y;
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
  hidden_delta[j * loss.N + i] = ddelta;
  for (int d = 0; d < ann.dim; ++d) {
    const int index = d * loss.N + i;
    const float q = descriptors[index] * scaler[d];
    // Keep the original energy derivative delta*q before applying the loss weight.
    const float energy_gradient = de * (delta * q);
    atomicAdd(
      grad + j * ann.dim + d,
      energy_gradient + ddelta * q + delta * (direction_q[index] * scaler[d]));
  }
  // Atoms without pairs have no output-layer contribution in the pair kernel.
  if (radial_count[i] == 0) {
    atomicAdd(grad + b0 + j, -de * delta);
    atomicAdd(grad + w1 + j, de * x);
  }
  if (j == 0) {
    atomicAdd(grad + w1 + ann.num_neurons1, -double(de));
  }
}

// Sum the Hessian product in neuron order after computing each neuron's contribution.
static __global__ void finish_descriptor_gradient(
  BatchLoss loss,
  GNEP::ANN ann,
  const float* scaler,
  const float* Fp,
  const double* hidden_delta,
  double* gradient_q)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= loss.N) {
    return;
  }
  const int d = blockIdx.y;
  const int index = d * loss.N + i;
  const float* w = ann.w0[loss.type[i]];
  const float de = loss.energy_factor(loss.batch[i]);
  double h = 0.0;
  for (int j = 0; j < ann.num_neurons1; ++j) {
    h += w[j * ann.dim + d] * hidden_delta[j * loss.N + i];
  }
  gradient_q[index] = de * Fp[index] + scaler[d] * h;
}
// Keep the per-pair reduction of w1 and b0, adding the energy term once on
// the first radial pair. Reassociating these sums can amplify Adam roundoff.
template <bool Angular, bool Expand>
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
  // Rotate the neuron order per lane without changing the terms in each dot product.
  const int shift = threadIdx.x % ann.num_neurons1;
  for (int lane = blockIdx.y; lane < ann.num_neurons1; lane += gridDim.y) {
    const int h = lane + shift >= ann.num_neurons1 ? lane + shift - ann.num_neurons1 : lane + shift;
    const float x = hidden[h * loss.N + i];
    const float deriv = 1.0f - x * x;
    const float curvature = ann.w1[t][h] * (-2.0f * x * deriv);
    float f[2][3] = {}, v[2][6] = {};
#pragma unroll(Expand ? 4 : 1)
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
template <bool Angular, int Order = 0>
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
  GradientBuffer gradients)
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
  double* grad =
    gradients.copy(threadIdx.x) + loss.batch[i] * ann.num_para + ann.num_ann + pair.type_pair;
  // Preserve the generic angular loop order and its rounding.
  accumulate_output_gradient<Angular, !Angular || Order == 4>(
    i, j, basis, pair, loss, p, ann, sum_s, scaler, hidden, gradients.copy(blockIdx.x));
  if (Angular) {
    for (int k = blockIdx.y; k < basis; k += gridDim.y) {
      constexpr int size = Order ? Order * (Order + 2) : NUM_OF_ABC;
      float s[size], grad_s[3 * size];
      calculate_s_i1(
        Order ? Order : p.L_max, pair.distance, pair.r, pair.fn[k], pair.fnp[k], s, grad_s);
      // Each lane owns its column. Staging the projected modes here shortens
      // their register lifetimes without a cross-thread reduction.
      __shared__ volatile double projected[Order ? size : 1][pair_block_size];
      if (Order) {
#pragma unroll
        for (int m = 0; m < size; ++m) {
          projected[m][threadIdx.x] = pair.project(grad_s + 3 * m);
        }
      }
      __shared__ volatile float values[Order ? size : 1][pair_block_size];
      if (Order) {
#pragma unroll
        for (int m = 0; m < size; ++m) {
          values[m][threadIdx.x] = s[m];
        }
      }
      const int na = p.n_max_angular + 1;
      for (int n = 0; n < na; ++n) {
        double dc = 0.0;
#pragma unroll
        for (int l = 1; l <= (Order ? Order : MAX_L_GNEP); ++l) {
          if (!Order && l > p.L_max) {
            break;
          }
          const int d = p.n_max_radial + 1 + (l - 1) * (p.n_max_angular + 1) + n;
          const int index = d * loss.N + i;
          double qc = 0.0, dqc = 0.0;
#pragma unroll
          for (int m = l * l - 1; m < l * (l + 2); ++m) {
            const int a = (n * NUM_OF_ABC + m) * loss.N + i;
            const double factor = (m == l * l - 1 ? 2.0 : 4.0) * C3B[m];
            const float mode = Order ? values[m][threadIdx.x] : s[m];
            qc += factor * sum_s[a] * mode;
            dqc += factor *
                   (sum_s[a] * (Order ? projected[m][threadIdx.x] : pair.project(grad_s + 3 * m)) +
                    direction_s[a] * mode);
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
      for (int k = blockIdx.y; k < basis; k += gridDim.y) {
        const double dc = gradient_q[index] * pair.fn[k] + Fp[index] * dr * pair.fnp[k];
        atomicAdd(grad + (n * basis + k) * p.num_types_sq, dc);
      }
    }
  }
}

// Finish each configuration before the ordered reduction across devices.
static __global__ void merge_gradient_copies(GradientBuffer gradients)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= gradients.pitch) {
    return;
  }
  double total = gradients.data[i];
  for (int j = 1; j <= gradients.mask; ++j) {
    total += gradients.data[j * gradients.pitch + i];
  }
  gradients.data[i] = total;
}

struct PairForces {
  float* x;
  float* y;
  float* z;
};

struct Virial {
  float xx, yy, zz, xy, yz, zx;

  __device__ void add(const float* r, const float* f)
  {
    xx -= r[0] * f[0];
    yy -= r[1] * f[1];
    zz -= r[2] * f[2];
    xy -= r[0] * f[1];
    yz -= r[1] * f[2];
    zx -= r[2] * f[0];
  }

  __device__ void store(int i, int N, bool angular, float* v) const
  {
    v[i] += xx;
    v[i + N] += yy;
    v[i + 2 * N] += zz;
    if (angular) {
      v[i + 3 * N] += xy;
      v[i + 4 * N] += yz;
      v[i + 5 * N] += zx;
    } else {
      v[i + 3 * N] = xy;
      v[i + 4 * N] = yz;
      v[i + 5 * N] = zx;
    }
  }
};

template <bool Angular, int Order = 0>
static __global__ void find_pair_force(
  int N,
  Neighbors neighbors,
  GNEP::ParaMB p,
  GNEP::ANN ann,
  const int* type,
  const float* fp,
  const float* sum_s,
  bool requires_grad,
  GNEPForceSum* fx,
  GNEPForceSum* fy,
  GNEPForceSum* fz,
  float* virial,
  PairForces pairs,
  AngularTerms terms)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= N) {
    return;
  }

  Virial v = {};
  const int t1 = type[i];
  const int basis = Angular ? p.basis_size_angular : p.basis_size_radial;
  const int n_max = Angular ? p.n_max_angular : p.n_max_radial;
  const float* cutoff = Angular ? p.rc_angular : p.rc_radial;
  for (int j = blockIdx.y; j < neighbors.count[i]; j += gridDim.y) {
    const int index = j * N + i;
    const int n2 = neighbors.list[index];
    const int t2 = type[n2];
    float r[3] = {neighbors.x[index], neighbors.y[index], neighbors.z[index]};
    const float distance = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float rc = (cutoff[t1] + cutoff[t2]) * 0.5f;
    float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    find_fc_and_fcp(rc, 1.0f / rc, distance, fc, fcp);
    find_fn_and_fnp(basis, 1.0f / rc, distance, fc, fcp, fn, fnp);
    const int type_pair = t1 * p.num_types + t2 + (Angular ? p.num_c_radial : 0);
    float f[3] = {};
    for (int n = 0; n <= n_max; ++n) {
      float gn = 0.0f, gnp = 0.0f;
      for (int k = 0; k <= basis; ++k) {
        const float c = ann.c[(n * (basis + 1) + k) * p.num_types_sq + type_pair];
        if (Angular) {
          gn += fn[k] * c;
        }
        gnp += fnp[k] * c;
      }
      if (Angular) {
        if (terms.value) {
          const size_t pos = (size_t(j) * (n_max + 1) + n) * N + i;
          terms.value[pos] = gn;
          terms.derivative[pos] = gnp;
        }
        accumulate_f12(
          N,
          requires_grad,
          Order ? Order : p.L_max,
          n,
          n_max + 1,
          distance,
          r,
          gn,
          gnp,
          fp + (p.n_max_radial + 1) * N + i,
          sum_s + i,
          f);
      } else {
        const float scale = fp[i + n * N] * gnp;
        for (int a = 0; a < 3; ++a) {
          f[a] += scale * ((1.0f / distance) * r[a]);
        }
      }
    }
    fx[i].add(f[0]);
    fy[i].add(f[1]);
    fz[i].add(f[2]);
    fx[n2].add(-f[0]);
    fy[n2].add(-f[1]);
    fz[n2].add(-f[2]);
    if (gridDim.y > 1) {
      pairs.x[index] = f[0];
      pairs.y[index] = f[1];
      pairs.z[index] = f[2];
    } else {
      v.add(r, f);
    }
  }
  if (gridDim.y == 1) {
    v.store(i, N, Angular, virial);
  }
}

// Preserve the original FP32 summation order even when neighbors run in parallel.
static __global__ void
sum_virial(int N, Neighbors neighbors, PairForces pairs, bool angular, float* virial)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= N) {
    return;
  }
  // Components are independent. Sum directed neighbors in their original order.
  const int d = blockIdx.y % 3;
  const float* r = d == 0 ? neighbors.x : d == 1 ? neighbors.y : neighbors.z;
  const int k = (d + (blockIdx.y >= 3)) % 3;
  const float* f = k == 0 ? pairs.x : k == 1 ? pairs.y : pairs.z;
  float value = 0.0f;
  for (int j = 0; j < neighbors.count[i]; ++j) {
    const int a = j * N + i;
    value -= r[a] * f[a];
  }
  const int a = i + blockIdx.y * N;
  if (angular || blockIdx.y < 3) {
    virial[a] += value;
  } else {
    virial[a] = value;
  }
}
} // namespace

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
  GNEPForceSum* g_fx,
  GNEPForceSum* g_fy,
  GNEPForceSum* g_fz,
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

      g_fx[n1].add(f12[0]);
      g_fy[n1].add(f12[1]);
      g_fz[n1].add(f12[2]);
      g_fx[n2].add(-f12[0]);
      g_fy[n2].add(-f12[1]);
      g_fz[n2].add(-f12[2]);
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

static __global__ void store_force(int n, const GNEPForceSum* sums, float* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    force[i] = static_cast<float>(sums[i].total());
  }
}

// Each block is one warp. Split independent work only while the grid is small.
static int split_count(int blocks, int items, int sm_count)
{
  return std::max(1, std::min(items, 1 + (8 * sm_count - 1) / blocks));
}

static __global__ void copy_peer_parameters(int n, const float* source, float* replica)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    replica[i] = source[i];
  }
}

void GNEP::find_force(
  Parameters& para,
  const float* parameters,
  bool require_grad,
  Dataset& shard,
  bool calculate_q_scaler,
  bool calculate_error,
  int global_num_configurations,
  int global_num_atoms,
  int global_virial_components)
{
  const int device_id = shard.device_id;
  CHECK(cudaSetDevice(device_id));
  auto& replica = contexts[device_id]->data.parameters;
  if (replica.size() > 0) {
    if (require_grad && contexts[0]->gradients.peer_sum.size()) {
      copy_peer_parameters<<<(replica.size() + 127) / 128, 128>>>(
        replica.size(), contexts[0]->ann.w0[0], replica.data());
      GPU_CHECK_KERNEL
    } else if (require_grad) {
      replica.copy_from_host_async(parameters, nullptr);
    } else {
      replica.copy_from_host(parameters);
    }
  }
  if (require_grad) {
    contexts[device_id]->gradients.grad_sum.fill(0.0);
  }

  const int block_size = pair_block_size;
  const int grid_size = (shard.N - 1) / block_size + 1;

  GNEP_Data& data = contexts[device_id]->data;
  // Coordinates, cells, cutoffs and atom order are fixed for the lifetime of each shard.
  const bool cached = shard.neighbors != nullptr;
  const bool small_grid = grid_size <= 4 * data.sm_count;
  // Reuse the fixed test geometry and small merged training lists across reports.
  const bool repeat_prediction = !para.prediction && !require_grad &&
                                 (calculate_error || small_grid) &&
                                 para.epoch >= 20LL * para.output_interval;
  if (!cached && (calculate_q_scaler || repeat_prediction)) {
    const size_t radial = size_t(shard.N) * shard.max_NN_radial;
    const size_t angular = size_t(shard.N) * shard.max_NN_angular;
    const size_t bytes =
      2 * size_t(shard.N) * sizeof(int) + (radial + angular) * (sizeof(int) + 3 * sizeof(float));
    if (bytes <= data.cache_bytes) {
      shard.neighbors.reset(new GNEPNeighbors);
      shard.neighbors->resize(shard.N, radial, angular);
      data.cache_bytes -= bytes;
      // Training caches its shards before capture fixes the workspace addresses.
      if (grid_size <= data.sm_count && !data.capture.get()) {
        data.max_radial_terms = std::max(data.max_radial_terms, radial * (paramb.n_max_radial + 1));
      }
    }
  }
  auto& neighbors = shard.neighbors ? *shard.neighbors : data.neighbors;
  const bool train = require_grad && calculate_error && !calculate_q_scaler;
  if (train && shard.training_graph) {
    CHECK(cudaGraphLaunch(shard.training_graph, nullptr));
    return;
  }

  // Only replay fixed geometry. Parameters change in place before each launch.
  // Allow for graph storage in the same device budget as cached neighbor lists.
  constexpr size_t graph_bytes = 512 * 1024;
  cudaStream_t stream = nullptr;
  if (
    train && cached && grid_size <= data.sm_count && para.epoch >= 20 &&
    data.cache_bytes >= graph_bytes) {
    if (!data.capture.get()) {
      data.capture.create(device_id);
      const size_t bytes = data.max_radial_terms * sizeof(double);
      if (bytes <= data.cache_bytes - graph_bytes) {
        data.radial_scratch.resize(data.max_radial_terms);
        data.cache_bytes -= bytes;
        data.radial_stream.create(device_id);
        data.loss_ready.create(device_id);
        data.radial_ready.create(device_id);
      }
    }
    stream = data.capture.get();
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  }
  if (!cached) {
    gpu_find_neighbor_list<<<(shard.N - 1) / 256 + 1, 256>>>(
      paramb,
      shard.N,
      shard.batch_idx.data(),
      shard.Na.data(),
      shard.Na_sum.data(),
      shard.type.data(),
      shard.box.data(),
      shard.box_original.data(),
      shard.num_cell.data(),
      shard.r.data(),
      shard.r.data() + shard.N,
      shard.r.data() + shard.N * 2,
      neighbors.NN_radial.data(),
      neighbors.NL_radial.data(),
      neighbors.NN_angular.data(),
      neighbors.NL_angular.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data());
    GPU_CHECK_KERNEL
  }
  if (calculate_q_scaler && para.restart > 0) {
    // Keep the neighbor cache but use the descriptor scale from the loaded model.
    return;
  }
  // Stage the neighbor terms before the angular sums need this workspace.
  const int nr = paramb.n_max_radial + 1;
  const bool split_channels = grid_size <= data.sm_count;
  const size_t radial_terms = size_t(shard.max_NN_radial) * nr * shard.N;
  const int groups = split_channels && radial_terms <= data.sum_fxyz.size()
                       ? split_count(grid_size, shard.max_NN_radial, data.sm_count)
                       : 1;
  const int channels = split_channels ? split_count(grid_size * groups, nr, data.sm_count) : 1;
  const auto radial_kernel =
    groups > 1 ? find_descriptors_radial<true> : find_descriptors_radial<false>;
  radial_kernel<<<dim3(grid_size, channels, groups), block_size, 0, stream>>>(
    shard.N,
    neighbors.NN_radial.data(),
    neighbors.NL_radial.data(),
    paramb,
    contexts[device_id]->ann,
    shard.type.data(),
    neighbors.x12_radial.data(),
    neighbors.y12_radial.data(),
    neighbors.z12_radial.data(),
    groups > 1 ? data.sum_fxyz.data() : data.descriptors.data());
  GPU_CHECK_KERNEL

  if (groups > 1) {
    sum_radial_terms<<<dim3(grid_size, nr), block_size, 0, stream>>>(
      shard.N, neighbors.NN_radial.data(), data.sum_fxyz.data(), data.descriptors.data());
    GPU_CHECK_KERNEL
  }

  find_descriptors_angular<<<dim3(grid_size, paramb.n_max_angular + 1), block_size, 0, stream>>>(
    shard.N,
    neighbors.NN_angular.data(),
    neighbors.NL_angular.data(),
    paramb,
    contexts[device_id]->ann,
    shard.type.data(),
    neighbors.x12_angular.data(),
    neighbors.y12_angular.data(),
    neighbors.z12_angular.data(),
    contexts[device_id]->data.descriptors.data(),
    contexts[device_id]->data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  if (para.prediction == 1 && para.output_descriptor >= 1) {
    FILE* fid_descriptor = my_fopen("descriptor.out", "a");
    std::vector<float> descriptor_cpu(contexts[device_id]->data.descriptors.size());
    contexts[device_id]->data.descriptors.copy_to_host(descriptor_cpu.data());
    for (int nc = 0; nc < shard.Nc; ++nc) {
      float q_structure[MAX_DIM] = {0.0f};
      for (int na = 0; na < shard.Na_cpu[nc]; ++na) {
        int n = shard.Na_sum_cpu[nc] + na;
        for (int d = 0; d < contexts[device_id]->ann.dim; ++d) {
          float q = descriptor_cpu[n + d * shard.N] * para.q_scaler_cpu[d];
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
          fprintf(fid_descriptor, "%g ", q_structure[d] / shard.Na_cpu[nc]);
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
      shard.N,
      contexts[device_id]->data.descriptors.data(),
      para.s_max_gpu(device_id).data(),
      para.s_min_gpu(device_id).data());
    GPU_CHECK_KERNEL
    // The initialization pass only collects extrema. Scaling requires all batches and devices.
    return;
  }

  const ANN& ann = contexts[device_id]->ann;
  // Accumulate cancelling neighbor contributions in double precision before rounding once.
  GNEPForceSum* fx = data.force_sum.data();
  GNEPForceSum* fy = fx + shard.N;
  GNEPForceSum* fz = fy + shard.N;
  zero_force<<<grid_size, block_size, 0, stream>>>(
    shard.N,
    fx,
    fy,
    fz,
    shard.virial.data(),
    shard.virial.data() + shard.N,
    shard.virial.data() + 2 * shard.N);
  GPU_CHECK_KERNEL

  apply_hidden<<<dim3(grid_size, ann.num_neurons1), block_size, 0, stream>>>(
    shard.N,
    ann,
    shard.type.data(),
    data.descriptors.data(),
    para.q_scaler_gpu(device_id).data(),
    data.hidden.data());
  GPU_CHECK_KERNEL
  apply_output<<<dim3(grid_size, ann.dim + 1), block_size, 0, stream>>>(
    shard.N,
    ann,
    shard.type.data(),
    data.hidden.data(),
    para.q_scaler_gpu(device_id).data(),
    shard.energy.data(),
    data.Fp.data());
  GPU_CHECK_KERNEL
  const Neighbors radial = {
    neighbors.NN_radial.data(),
    neighbors.NL_radial.data(),
    neighbors.x12_radial.data(),
    neighbors.y12_radial.data(),
    neighbors.z12_radial.data()};
  const Neighbors angular = {
    neighbors.NN_angular.data(),
    neighbors.NL_angular.data(),
    neighbors.x12_angular.data(),
    neighbors.y12_angular.data(),
    neighbors.z12_angular.data()};

  // A cached list leaves the device's regular neighbor workspace free for pair forces.
  const bool split_pairs = cached && small_grid;

  const int radial_groups =
    split_pairs ? split_count(grid_size, shard.max_NN_radial, data.sm_count) : 1;
  const PairForces radial_forces = {
    data.neighbors.x12_radial.data(),
    data.neighbors.y12_radial.data(),
    data.neighbors.z12_radial.data()};
  find_pair_force<false><<<dim3(grid_size, radial_groups), block_size, 0, stream>>>(
    shard.N,
    radial,
    paramb,
    ann,
    shard.type.data(),
    data.Fp.data(),
    data.sum_fxyz.data(),
    require_grad,
    fx,
    fy,
    fz,
    shard.virial.data(),
    radial_forces,
    AngularTerms{});
  GPU_CHECK_KERNEL
  if (radial_groups > 1) {
    sum_virial<<<dim3(grid_size, 6), block_size, 0, stream>>>(
      shard.N, radial, radial_forces, false, shard.virial.data());
    GPU_CHECK_KERNEL
  }

  // The ordered radial virial sum has finished with this scratch space.
  AngularTerms terms = {};
  const size_t count = size_t(shard.N) * shard.max_NN_angular * (paramb.n_max_angular + 1);
  if (require_grad && split_pairs && count <= data.neighbors.x12_radial.size()) {
    terms = {data.neighbors.x12_radial.data(), data.neighbors.y12_radial.data()};
  }
  const int angular_groups =
    split_pairs ? split_count(grid_size, shard.max_NN_angular, data.sm_count) : 1;
  const PairForces angular_forces = {
    data.neighbors.x12_angular.data(),
    data.neighbors.y12_angular.data(),
    data.neighbors.z12_angular.data()};
  const auto angular_force = paramb.L_max == 4 ? find_pair_force<true, 4> : find_pair_force<true>;
  angular_force<<<dim3(grid_size, angular_groups), block_size, 0, stream>>>(
    shard.N,
    angular,
    paramb,
    ann,
    shard.type.data(),
    data.Fp.data(),
    data.sum_fxyz.data(),
    require_grad,
    fx,
    fy,
    fz,
    shard.virial.data(),
    angular_forces,
    terms);
  GPU_CHECK_KERNEL
  if (angular_groups > 1) {
    sum_virial<<<dim3(grid_size, 6), block_size, 0, stream>>>(
      shard.N, angular, angular_forces, true, shard.virial.data());
    GPU_CHECK_KERNEL
  }

  if (zbl.enabled) {
    find_force_ZBL<<<grid_size, block_size, 0, stream>>>(
      shard.N,
      paramb,
      zbl,
      neighbors.NN_angular.data(),
      neighbors.NL_angular.data(),
      shard.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      fx,
      fy,
      fz,
      shard.virial.data(),
      shard.energy.data());
    GPU_CHECK_KERNEL
  }
  const int num_components = 3 * shard.N;
  store_force<<<(num_components - 1) / 256 + 1, 256, 0, stream>>>(
    num_components, data.force_sum.data(), shard.force.data());
  GPU_CHECK_KERNEL

  if (!calculate_error) {
    return;
  }
  gpu_sum_pe_error<<<shard.Nc, 256, sizeof(float) * 256, stream>>>(
    shard.Na.data(),
    shard.Na_sum.data(),
    shard.energy.data(),
    shard.energy_ref_gpu.data(),
    shard.diff_gpu_e.data(),
    shard.error_gpu.data());
  GPU_CHECK_KERNEL
  float shear_weight = require_grad ? para.lambda_shear * para.lambda_shear : 1.0f;
  gpu_sum_virial_error<<<shard.Nc, 256, sizeof(float) * 256 * 6, stream>>>(
    shard.N,
    shear_weight,
    shard.Na.data(),
    shard.Na_sum.data(),
    shard.virial.data(),
    shard.virial_ref_gpu.data(),
    shard.diff_gpu_v.data(),
    shard.error_gpu.data() + shard.Nc);
  GPU_CHECK_KERNEL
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
    // The two directions read the same residuals and fill disjoint descriptor ranges.
    // In a captured fork they also need disjoint temporary storage.
    const bool parallel = stream && data.radial_stream.valid();
    if (parallel) {
      data.loss_ready.record(data.capture);
      data.radial_stream.wait(data.loss_ready);
    }
    const auto radial_stream = parallel ? data.radial_stream.get() : stream;
    auto& scratch = parallel ? data.radial_scratch : data.direction_s;
    const int rows = split_channels && radial_terms <= scratch.size()
                       ? split_count(grid_size * nr, shard.max_NN_radial, data.sm_count)
                       : 1;
    radial_direction<<<dim3(grid_size, nr, rows), block_size, 0, radial_stream>>>(
      loss, radial, paramb, ann, scratch.data(), data.direction_q.data());
    GPU_CHECK_KERNEL
    if (rows > 1) {
      sum_radial_terms<<<dim3(grid_size, nr), block_size, 0, radial_stream>>>(
        shard.N, radial.count, scratch.data(), data.direction_q.data());
      GPU_CHECK_KERNEL
    }
    if (paramb.L_max > 0) {
      const auto direction = terms.value ? angular_direction<true> : angular_direction<false>;
      direction<<<dim3(grid_size, paramb.n_max_angular + 1, paramb.L_max), block_size, 0, stream>>>(
        loss,
        angular,
        paramb,
        ann,
        data.sum_fxyz.data(),
        data.direction_s.data(),
        data.direction_q.data(),
        terms);
      GPU_CHECK_KERNEL
    }
    if (parallel) {
      data.radial_ready.record(data.radial_stream);
      data.capture.wait(data.radial_ready);
    }
    const int limit = gradient_row_limit(ann.num_para) / shard.Nc;
    int copies = 1;
    while (copies < pair_block_size && 2 * copies <= limit) {
      copies *= 2;
    }
    const int pitch = copies > 1 ? shard.Nc * ann.num_para : 0;
    GradientBuffer gradients{contexts[device_id]->gradients.grad_sum.data(), pitch, copies - 1};
    ann_gradient<<<dim3(grid_size, ann.num_neurons1), block_size, 0, stream>>>(
      loss,
      ann,
      radial.count,
      data.descriptors.data(),
      para.q_scaler_gpu(device_id).data(),
      data.hidden.data(),
      data.direction_q.data(),
      gradients,
      data.hidden_delta.data());
    GPU_CHECK_KERNEL
    finish_descriptor_gradient<<<dim3(grid_size, ann.dim), block_size, 0, stream>>>(
      loss,
      ann,
      para.q_scaler_gpu(device_id).data(),
      data.Fp.data(),
      data.hidden_delta.data(),
      data.gradient_q.data());
    GPU_CHECK_KERNEL
    if (shard.max_NN_radial > 0) {
      const int blocks = grid_size * shard.max_NN_radial;
      const int slices = split_count(blocks, paramb.basis_size_radial + 1, data.sm_count);
      coefficient_gradient<false><<<dim3(blocks, slices), block_size, 0, stream>>>(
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
        gradients);
      GPU_CHECK_KERNEL
    }
    if (paramb.L_max > 0 && shard.max_NN_angular > 0) {
      const int blocks = grid_size * shard.max_NN_angular;
      const int slices = split_count(blocks, paramb.basis_size_angular + 1, data.sm_count);
      // Only the default order stages projected moments in shared memory.
      const auto kernel =
        paramb.L_max == 4 ? coefficient_gradient<true, 4> : coefficient_gradient<true>;
      kernel<<<dim3(blocks, slices), block_size, 0, stream>>>(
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
        gradients);
      GPU_CHECK_KERNEL
    }
    if (copies > 1) {
      merge_gradient_copies<<<(pitch + 255) / 256, 256, 0, stream>>>(gradients);
      GPU_CHECK_KERNEL
    }
    if (stream) {
      cudaGraph_t graph;
      CHECK(cudaStreamEndCapture(stream, &graph));
      CHECK(cudaGraphInstantiate(&shard.training_graph, graph, nullptr, nullptr, 0));
      CHECK(cudaGraphDestroy(graph));
      data.cache_bytes -= graph_bytes;
      CHECK(cudaGraphLaunch(shard.training_graph, nullptr));
    }
  }
}
