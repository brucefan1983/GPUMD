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
Add random forces with zero mean and specified variance.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "add_random_force.cuh"
#include "model/atom.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#include <vector>

static __global__ void initialize_curand_states(gpurandState* state, int N, int seed, const int* id)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurand_init(seed, id ? id[n] : n, 0, &state[n]);
  }
}

static __global__ void add_random_force(
  const int N,
  const double force_variance,
  gpurandState* g_state,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurandState state = g_state[n];
    g_fx[n] += force_variance * gpurand_normal_double(&state);
    g_fy[n] += force_variance * gpurand_normal_double(&state);
    g_fz[n] += force_variance * gpurand_normal_double(&state);
    g_state[n] = state;
  }
}

// get the total force
static __global__ void
gpu_sum_force(int N, double* g_fx, double* g_fy, double* g_fz, double* total_force)
{
  //<<<3, 1024>>>
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_f[1024];
  double f = 0.0;

  switch (bid) {
    case 0:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fx[n];
      }
      break;
    case 1:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fy[n];
      }
      break;
    case 2:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fz[n];
      }
      break;
  }
  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    total_force[bid] = s_f[0];
  }
}

// correct the total force
static __global__ void gpu_correct_force(
  int N, double one_over_N, double* g_fx, double* g_fy, double* g_fz, const double* total_force)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_fx[i] -= total_force[0] * one_over_N;
    g_fy[i] -= total_force[1] * one_over_N;
    g_fz[i] -= total_force[2] * one_over_N;
  }
}

void Add_Random_Force::apply_random_force(Atom& atom)
{
  curand_states_.update(multigpu_);
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  double total[3] = {};
  for (int p = 0; p < count; ++p) {
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    const int n = local.number_of_atoms;
    if (!n) {
      continue;
    }
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    const auto stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    auto* f = local.force_per_atom.data();
    add_random_force<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
      n, force_variance_, curand_states_.data(p), f, f + n, f + 2 * n);
    GPU_CHECK_KERNEL
    gpu_sum_force<<<3, 1024, 0, stream>>>(n, f, f + n, f + 2 * n, sums_[p].data());
    GPU_CHECK_KERNEL
    if (multigpu_) {
      double partial[3];
      sums_[p].copy_to_host_async(partial, stream);
      CHECK(gpuStreamSynchronize(stream));
      for (int d = 0; d < 3; ++d) {
        total[d] += partial[d];
      }
    }
  }
  for (int p = 0; p < count; ++p) {
    Atom& local = multigpu_ ? multigpu_->local_atom(p) : atom;
    const int n = local.number_of_atoms;
    if (!n) {
      continue;
    }
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    const auto stream = multigpu_ ? multigpu_->stream(p) : nullptr;
    if (multigpu_) {
      sums_[p].copy_from_host_async(total, stream);
      CHECK(gpuStreamSynchronize(stream));
    }
    auto* f = local.force_per_atom.data();
    gpu_correct_force<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
      n, 1.0 / atom.number_of_atoms, f, f + n, f + 2 * n, sums_[p].data());
    GPU_CHECK_KERNEL
  }
}

void Add_Random_Force::setup_force(
  const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  curand_states_.initialize(multigpu_, atom.number_of_atoms);
  const int count = multigpu_ ? multigpu_->number_of_partitions() : 1;
  sums_.resize(count);
  for (int p = 0; p < count; ++p) {
    gpu_detail::Device_Guard guard(multigpu_ ? multigpu_->device_id(p) : 0, multigpu_ != nullptr);
    sums_[p].resize(3);
    const int n = multigpu_ ? multigpu_->local_atom(p).number_of_atoms : atom.number_of_atoms;
    if (n) {
      const auto stream = multigpu_ ? multigpu_->stream(p) : nullptr;
      const int* id = multigpu_ ? multigpu_->partition(p).global_id.data() : nullptr;
      initialize_curand_states<<<(n - 1) / 128 + 1, 128, 0, stream>>>(
        curand_states_.data(p), n, seed_, id);
      GPU_CHECK_KERNEL
    }
  }
  apply_random_force(atom);
}

void Add_Random_Force::post_force(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_random_force(atom);
}

Add_Random_Force::Add_Random_Force(const std::vector<std::string>& tokens, int)
{
  const int num_param = tokens.size();
  action_name = "add_random_force";
  printf("Add force.\n");

  // check the number of parameters
  if (num_param != 2) {
    PRINT_INPUT_ERROR("add_random_force should have 1 parameter.\n");
  }

  // parse force variance
  if (!is_valid_real(tokens[1], &force_variance_)) {
    PRINT_INPUT_ERROR("force variance should be a number.\n");
  }
  if (force_variance_ < 0) {
    PRINT_INPUT_ERROR("force variance should >= 0.\n");
  }

  seed_ = rand();
}
