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
------------------------------------------------------------------------------*/

#include "add_random_force.cuh"
#include "integrate/integrate.cuh"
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
  double* force,
  double* random_force)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurandState state = g_state[n];
    for (int d = 0; d < 3; ++d) {
      const int i = d * N + n;
      const double previous = force[i];
      force[i] += force_variance * gpurand_normal_double(&state);
      if (random_force)
        random_force[i] = force[i] - previous;
    }
    g_state[n] = state;
  }
}

void Add_Random_Force::apply_random_force(Atom& atom)
{
  curand_states_.update();
  for (auto view : get_local_atoms(atom)) {
    const int p = view.index;
    const int n = view.atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = view.stream;
    auto* f = view.atom.force_per_atom.data();
    add_random_force<<<(n - 1) / 64 + 1, 64, 0, stream>>>(
      n,
      force_variance_,
      curand_states_.data(p),
      f,
      random_force_.fields().empty() ? nullptr : random_force_.data(p));
    GPU_CHECK_KERNEL
    sum_components(n, 3, f, sums_[p].data(), 1, stream);
  }
  share_sum(sums_, 3);
  for (auto view : get_local_atoms(atom)) {
    const int p = view.index;
    const int n = view.atom.number_of_atoms;
    if (!n)
      continue;
    const auto stream = view.stream;
    auto* f = view.atom.force_per_atom.data();
    remove_mean_force(n, atom.number_of_atoms, f, sums_[p].data(), stream);
    if (!random_force_.fields().empty())
      remove_mean_force(n, atom.number_of_atoms, random_force_.data(p), sums_[p].data(), stream);
  }
}

void Add_Random_Force::setup_force(
  const double, Integrate& integrate, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  curand_states_.initialize(get_local_atoms(atom), seed_);
  sums_.resize(local_count());
  for (auto local_atoms : get_local_atoms(atom))
    sums_[local_atoms.index].resize(3);
  if (integrate.repeats_force())
    random_force_.initialize(get_local_atoms(atom), 3);
  apply_random_force(atom);
}

void Add_Random_Force::post_force(
  const int, const double, Integrate&, std::vector<Group>&, Atom& atom, Box&, Force&)
{
  apply_random_force(atom);
}

void Add_Random_Force::reapply_force(int, const std::vector<Group>&, Atom& atom, Box&, Force&)
{
  add_atom_forces(atom, random_force_);
}

Add_Random_Force::Add_Random_Force(const std::vector<std::string>& tokens, int)
{
  apply_every_step();
  const int num_param = tokens.size();
  action_name = "add_random_force";
  printf("Add force.\n");

  if (num_param != 2) {
    PRINT_INPUT_ERROR("add_random_force should have 1 parameter.\n");
  }

  if (!is_valid_real(tokens[1], &force_variance_)) {
    PRINT_INPUT_ERROR("force variance should be a number.\n");
  }
  if (force_variance_ < 0) {
    PRINT_INPUT_ERROR("force variance should >= 0.\n");
  }

  seed_ = rand();
}
