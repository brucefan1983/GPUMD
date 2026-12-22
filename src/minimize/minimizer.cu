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
#include "model/atom.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>

constexpr int width_max = 11;

static __global__ void reduce_properties(
  int n, const double* force, const double* energy, const double* virial, double* totals)
{
  const int column = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ double sums[1024];
  double sum = 0;
  if (column == 0) {
    for (int i = t; i < 3 * n; i += 1024) {
      const double f = force[i];
      if (f * f > sum)
        sum = f * f;
    }
  } else {
    const double* input = column == 1 ? energy : virial + (column - 2) * n;
    for (int i = t; i < n; i += 1024)
      sum += input[i];
  }
  sums[t] = sum;
  __syncthreads();
  for (int offset = 512; offset; offset >>= 1) {
    if (t < offset)
      sums[t] = column == 0 ? fmax(sums[t], sums[t + offset]) : sums[t] + sums[t + offset];
    __syncthreads();
  }
  if (!t)
    totals[column] = sums[0];
}

void Minimizer::initialize_reduction(int width, bool pinned)
{
  totals_.resize(width);
  if (pinned)
    pinned_totals_.resize(width);
}

void Minimizer::read_totals(int width, double* result, gpuStream_t stream)
{
  if (stream) {
    totals_.copy_to_host_async(pinned_totals_.data(), width, stream);
    CHECK(gpuStreamSynchronize(stream));
    std::copy_n(pinned_totals_.data(), width, result);
  } else {
    totals_.copy_to_host(result, width);
  }
}

Minimizer::Properties Minimizer::measure(
  const GPU_Vector<double>& force,
  const GPU_Vector<double>& potential,
  const double* virial,
  gpuStream_t stream)
{
  const int width = virial ? width_max : 2;
  reduce_properties<<<width, 1024, 0, stream>>>(
    number_of_atoms_, force.data(), potential.data(), virial, totals_.data());
  GPU_CHECK_KERNEL
  double result[width_max];
  read_totals(width, result, stream);
  Properties values = {};
  values.force_max = std::sqrt(result[0]);
  values.energy = result[1];
  if (virial)
    std::copy_n(result + 2, 9, values.virial);
  return values;
}

Minimizer::Properties Minimizer::evaluate(
  Force& force,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& position_per_atom,
  std::vector<Group>& group,
  bool cell)
{
  force.compute(
    atom.number_of_atoms,
    box,
    position_per_atom,
    atom.type,
    group,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom);
  return measure(
    atom.force_per_atom, atom.potential_per_atom, cell ? atom.virial_per_atom.data() : nullptr);
}
