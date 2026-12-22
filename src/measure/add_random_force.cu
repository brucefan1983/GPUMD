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
#include "measure/transport/reduction.cuh"
#include "model/atom.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#include <vector>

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
  curand_states_.update(multigpu_);
  for (auto view : local_atoms(multigpu_, atom)) {
    const int p = view.index;
    const int n = view.atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = view.stream;
    auto* f = view.atom.force_per_atom.data();
    add_random_force<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
      n, force_variance_, curand_states_.data(p), f, f + n, f + 2 * n);
    GPU_CHECK_KERNEL
    sum_components(n, 3, f, sums_[p].data(), 1, stream);
  }
  double total[3];
  if (multigpu_)
    multigpu_->reduce_sum(sums_.data(), total, 3);
  for (auto view : local_atoms(multigpu_, atom)) {
    const int p = view.index;
    const int n = view.atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = view.stream;
    auto* f = view.atom.force_per_atom.data();
    if (multigpu_) {
      sums_[p].copy_from_host_async(total, stream);
      CHECK(gpuStreamSynchronize(stream));
    }
    remove_mean_force(n, atom.number_of_atoms, f, sums_[p].data(), stream);
  }
}

void Add_Random_Force::setup_force(
  const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  curand_states_.initialize(multigpu_, atom.number_of_atoms, seed_);
  sums_.resize(multigpu_ ? multigpu_->number_of_partitions() : 1);
  for (auto local : local_atoms(multigpu_, atom))
    sums_[local.index].resize(3);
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
