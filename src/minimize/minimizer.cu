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
The abstract base class (ABC) for the minimizer classes.

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "minimizer.cuh"
#include "multigpu/multigpu.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>

namespace
{

double reduce(const std::vector<double>& values, const double* weights = nullptr)
{
  double partial[1024] = {};
  for (size_t i = 0; i < values.size(); ++i)
    partial[i % 1024] += weights ? values[i] * weights[i] : values[i];
  for (int offset = 512; offset > 0; offset >>= 1) {
    for (int i = 0; i < offset; ++i)
      partial[i] += partial[i + offset];
  }
  return partial[0];
}

__global__ void gpu_calculate_total_potential(
  const int size,
  const int number_of_rounds,
  const double* potential_per_atom,
  const double* potential_per_atom_temp,
  double* total_potential)
{
  __shared__ double s_potential[1024];
  __shared__ double s_potential_temp[1024];
  s_potential[threadIdx.x] = 0.0;
  s_potential_temp[threadIdx.x] = 0.0;

  double potential = 0.0;
  double potential_temp = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = threadIdx.x + round * 1024;
    if (n < size) {
      potential += potential_per_atom[n];
      potential_temp += potential_per_atom_temp[n];
    }
  }

  s_potential[threadIdx.x] = potential;
  s_potential_temp[threadIdx.x] = potential_temp;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_potential[threadIdx.x] += s_potential[threadIdx.x + offset];
      s_potential_temp[threadIdx.x] += s_potential_temp[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    total_potential[0] = s_potential[0];
    total_potential[1] = s_potential_temp[0];
  }
}

__global__ void gpu_calculate_force_square_max(
  const int size,
  const int number_of_rounds,
  const double* force_per_atom,
  double* force_square_max)
{
  const int tid = threadIdx.x;

  __shared__ double s_force_square[1024];
  s_force_square[tid] = 0.0;

  double force_square = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    const int n = tid + round * 1024;
    if (n < size) {
      const double f = force_per_atom[n];
      if (f * f > force_square)
        force_square = f * f;
    }
  }

  s_force_square[tid] = force_square;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (s_force_square[tid + offset] > s_force_square[tid]) {
        s_force_square[tid] = s_force_square[tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    force_square_max[0] = s_force_square[0];
  }
}

} // namespace

void Minimizer::calculate_total_potential(const GPU_Vector<double>& potential_per_atom)
{
  const int size = potential_per_atom.size();
  const auto& trial =
    potential_per_atom_temp_.size() ? potential_per_atom_temp_ : potential_per_atom;
  const int number_of_rounds = (size - 1) / 1024 + 1;
  gpu_calculate_total_potential<<<1, 1024>>>(
    size, number_of_rounds, potential_per_atom.data(), trial.data(), total_potential_.data());

  total_potential_.copy_to_host(cpu_total_potential_.data());
}

void Minimizer::calculate_force_square_max(const GPU_Vector<double>& force_per_atom)
{
  const int size = force_per_atom.size();
  const int number_of_rounds = (size - 1) / 1024 + 1;
  gpu_calculate_force_square_max<<<1, 1024>>>(
    size, number_of_rounds, force_per_atom.data(), force_square_max_.data());

  force_square_max_.copy_to_host(cpu_force_square_max_.data());
}

void Minimizer::evaluate(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group)
{
  auto* multigpu = force.multigpu();
  if (multigpu) {
    force.compute(box, atom, group);
    multigpu->gather(&Atom::position_per_atom, cpu_position_);
    multigpu->gather(&Atom::force_per_atom, cpu_force_);
    multigpu->gather(&Atom::potential_per_atom, cpu_energy_);
    cpu_force_square_max_[0] = 0.0;
    for (double f : cpu_force_)
      cpu_force_square_max_[0] = std::max(cpu_force_square_max_[0], f * f);
    cpu_total_potential_[0] = reduce(cpu_energy_);
  } else {
    force.compute(
      atom.number_of_atoms,
      box,
      position_per_atom,
      atom.type,
      group,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom);
    calculate_force_square_max(atom.force_per_atom);
    calculate_total_potential(atom.potential_per_atom);
  }
}

double Minimizer::power() const { return reduce(cpu_velocity_, cpu_force_.data()); }

void Minimizer::update_velocity(double dt, double mass, double alpha, double threshold)
{
  const double f = sqrt(reduce(cpu_force_, cpu_force_.data()));
  const double v = sqrt(reduce(cpu_velocity_, cpu_velocity_.data()));
  double scale = f > threshold ? alpha * v / f : 0.0;
  for (size_t i = 0; i < cpu_velocity_.size(); ++i)
    cpu_velocity_[i] =
      (1 - alpha) * (cpu_velocity_[i] + dt / mass * cpu_force_[i]) + scale * cpu_force_[i];
}
