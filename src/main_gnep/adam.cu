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
 * This file contains the definitions of the Adam optimizer.
 * Use the Adam optimizer to fit potential parameters.
 * Reference:
 * Adam: A method for stochastic optimization
 * doi: 10.48550/arXiv.1412.6980

Major contributors:
  Hongfu Huang: Initial implementation.
------------------------------------------------------------------------------*/

#include "adam.cuh"
#include "device_guard.cuh"
#include "least_square.cuh"
#include "parameters.cuh"
#include "utilities/error.cuh"
#include <chrono>

static __global__ void initialize_curand_states(curandState* state, int N, int seed)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    curand_init(seed, n, 0, &state[n]);
  }
}

static __global__ void compute_gradient_norm(
  float* grad, const double* local, int n, float* clipping, const double* peer_sum, int peers)
{
  __shared__ float shared_sum[1024];
  const int tid = threadIdx.x;
  shared_sum[tid] = 0.0f;

  for (int i = tid; i < n; i += blockDim.x) {
    if (local) {
      // Match the host reduction order and round once before clipping.
      double sum = local[i];
      for (int p = 0; p < peers; ++p) {
        sum += peer_sum[size_t(p) * n + i];
      }
      grad[i] = static_cast<float>(sum);
    }
    shared_sum[tid] += grad[i] * grad[i];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sum[tid] += shared_sum[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float norm = sqrtf(shared_sum[0]);
    // Preserve the two separately rounded products of the host moving average.
    const float previous = clipping[0];
    const float average =
      previous < 0.0f ? norm : __fmul_rn(0.9f, previous) + __fmul_rn(0.1f, norm);
    const float limit = fminf(average, 10.0f);
    clipping[0] = average;
    clipping[1] = norm > limit ? limit / norm : 1.0f;
  }
}

static __global__ void apply_updates(
  const int N,
  const float lr,
  const float beta1,
  const float beta2,
  const float beta1_t,
  const float beta2_t,
  const float eps,
  const float weight_decay,
  const float* __restrict__ gradients,
  const float* __restrict__ clipping,
  float* __restrict__ m,
  float* __restrict__ v,
  float* __restrict__ parameters)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const float g = gradients[i] * clipping[1];
    // Match the separate moment kernel: round the previous moment's product first.
    m[i] = fmaf(1.0f - beta1, g, beta1 * m[i]);
    v[i] = fmaf((1.0f - beta2) * g, g, beta2 * v[i]);

    const float m_hat = m[i] / (1.0f - beta1_t);
    const float v_hat = v[i] / (1.0f - beta2_t);
    parameters[i] -= lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * parameters[i]);
  }
}

Adam::Adam(Parameters& para)
{
  DeviceGuard guard(0);
  // initialize the parameters
  number_of_variables = para.number_of_variables;
  weight_decay = para.weight_decay;

  // initialize the CPU vectors
  parameters.resize(number_of_variables);
  m.resize(number_of_variables, 0.0f);
  v.resize(number_of_variables, 0.0f);

  // initialize the GPU vectors
  gpu_parameters.resize(number_of_variables);
  gpu_m.resize(number_of_variables, 0.0f);
  gpu_v.resize(number_of_variables, 0.0f);
  gpu_gradient.resize(number_of_variables);
  gpu_clipping.resize(2, -1.0f);
  curand_states.resize(number_of_variables);
  initialize_curand_states<<<(number_of_variables - 1) / 128 + 1, 128>>>(
    curand_states.data(), number_of_variables, para.seed);
  GPU_CHECK_KERNEL
}

Adam::~Adam() { cudaSetDevice(0); }

static __global__ void gpu_create_paramters(
  const int dim,
  const int num_types,
  const int num_neurons1,
  const int number_of_variables_ann,
  const int number_of_variables,
  const float* energy_shift,
  curandState* g_state,
  float* g_parameters)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;

  if (n < number_of_variables_ann) {
    curandState state = g_state[n];
    int type_idx = (n * num_types) / number_of_variables_ann;
    int param_idx = n % ((dim + 2) * num_neurons1 + 1);
    if (param_idx < dim * num_neurons1) {
      float std = sqrt(2.0f / (dim + num_neurons1));
      g_parameters[n] = curand_normal(&state) * std;
    } else if (param_idx < (dim + 1) * num_neurons1) {
      g_parameters[n] = 0.01f * curand_normal(&state);
    } else if (param_idx < (dim + 2) * num_neurons1) {
      float std = sqrt(2.0f / (num_neurons1 + 1));
      g_parameters[n] = curand_normal(&state) * std;
    } else {
      // The forward pass subtracts this bias from the atomic energy.
      float mean = -energy_shift[type_idx];
      g_parameters[n] = mean + 0.01f * curand_normal(&state);
    }
  } else if (n < number_of_variables) {
    curandState state = g_state[n];
    float r1 = curand_normal(&state);
    float r2 = curand_uniform(&state) - 0.5f;
    g_parameters[n] = 0.1f * r1 + r2;
  }
}

void Adam::initialize_parameters(Parameters& para, const std::vector<Structure>& structures)
{
  DeviceGuard guard(0);
  FILE* fid_restart = fopen("gnep.restart", "r");
  if (fid_restart == NULL) {
    if (para.energy_shift) {
      const auto shifts = fit_energy_shifts(structures, para.num_types);
      para.energy_shift_gpu.copy_from_host(shifts.data());
      for (int t = 0; t < para.num_types; ++t) {
        printf("Energy shift for %s = %.9g eV/atom\n", para.elements[t].c_str(), shifts[t]);
      }
    }
    gpu_create_paramters<<<(number_of_variables - 1) / 128 + 1, 128>>>(
      para.dim,
      para.num_types,
      para.num_neurons1,
      para.number_of_variables_ann,
      para.number_of_variables,
      para.energy_shift_gpu.data(),
      curand_states.data(),
      gpu_parameters.data());
    GPU_CHECK_KERNEL
  } else {
    for (int n = 0; n < number_of_variables; ++n) {
      int count = fscanf(fid_restart, "%f", &parameters[n]);
      PRINT_SCANF_ERROR(count, 1, "Reading error for gnep.restart.");
    }
    fclose(fid_restart);
    gpu_parameters.copy_from_host(parameters.data());
  }
}

void Adam::update(float lr, const GPU_Pinned_Vector<float>& gradients)
{
  DeviceGuard guard(0);
  if (static_cast<int>(gradients.size()) != number_of_variables) {
    PRINT_INPUT_ERROR("Global gradient size does not match the number of variables.");
  }
  gpu_gradient.copy_from_host_async(gradients.data(), nullptr);
  update_device(lr, nullptr);
}

void Adam::update_device(float lr, const double* local_gradient, const double* peer_sum, int peers)
{
  const int block_size = 256;
  const int grid_size = (number_of_variables + block_size - 1) / block_size;

  compute_gradient_norm<<<1, 1024>>>(
    gpu_gradient.data(), local_gradient, number_of_variables, gpu_clipping.data(), peer_sum, peers);
  GPU_CHECK_KERNEL

  // calculate bias correction
  const float beta1_t = pow(beta1, step + 1);
  const float beta2_t = pow(beta2, step + 1);

  // apply parameter updates
  apply_updates<<<grid_size, block_size>>>(
    number_of_variables,
    lr,
    beta1,
    beta2,
    beta1_t,
    beta2_t,
    eps,
    weight_decay,
    gpu_gradient.data(),
    gpu_clipping.data(),
    gpu_m.data(),
    gpu_v.data(),
    gpu_parameters.data());
  GPU_CHECK_KERNEL

  step++;
}

bool Adam::output_parameters(const std::vector<float>& snapshot)
{
  FILE* fid = fopen("gnep.restart", "w");
  if (fid == nullptr) {
    return false;
  }
  for (float value : snapshot) {
    fprintf(fid, "%15.7e\n", value);
  }
  const bool failed = ferror(fid);
  return fclose(fid) == 0 && !failed;
}

float* Adam::get_parameters()
{
  CHECK(cudaSetDevice(0));
  gpu_parameters.copy_to_host(parameters.data());
  return parameters.data();
}

#ifdef GNEP_TEST_DIAGNOSTICS
void Adam::copy_moments_to_host(std::vector<float>& first, std::vector<float>& second)
{
  DeviceGuard guard(0);
  first.resize(number_of_variables);
  second.resize(number_of_variables);
  gpu_m.copy_to_host(first.data());
  gpu_v.copy_to_host(second.data());
}
#endif
