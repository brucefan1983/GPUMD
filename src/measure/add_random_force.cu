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
#include "transport/reduction.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#include <vector>

static __global__ void initialize_curand_states(gpurandState* state, int N, int seed)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurand_init(seed, n, 0, &state[n]);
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

void Add_Random_Force::apply_random_force(Atom& atom)
{
  const int n = atom.number_of_atoms;
  double* force = atom.force_per_atom.data();
  add_random_force<<<(n - 1) / 64 + 1, 64>>>(
    n, force_variance_, curand_states_.data(), force, force + n, force + 2 * n);
  GPU_CHECK_KERNEL

  remove_mean_force(n, force, total_force_.data());
}

void Add_Random_Force::setup_force(
  const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_random_force(atom);
}

void Add_Random_Force::post_force(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_random_force(atom);
}

Add_Random_Force::Add_Random_Force(const std::vector<std::string>& tokens, int number_of_atoms)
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

  total_force_.resize(3);
  curand_states_.resize(number_of_atoms);
  int grid_size = (number_of_atoms - 1) / 128 + 1;
  initialize_curand_states<<<grid_size, 128>>>(curand_states_.data(), number_of_atoms, rand());
  GPU_CHECK_KERNEL
}
