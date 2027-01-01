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

#include "force/force.cuh"
#include "minimizer.cuh"
#include "model/local_atoms.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>

constexpr int width_max = 11;

static __global__ void reduce_properties(
  int n,
  Fixed_Components fixed,
  const double* force,
  const double* energy,
  const double* virial,
  double* totals)
{
  const int column = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ double sums[1024];
  double sum = 0;
  if (column == 0) {
    for (int i = t; i < 3 * n; i += 1024) {
      const double f = force[i];
      if (!isfinite(f))
        sum = INFINITY;
      else if (!fixed_component(fixed, i, n))
        sum = fmax(sum, fabs(f));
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

void Minimizer::run(
  Force& force,
  Box& box,
  Atom& atom,
  std::vector<Group>& group,
  int fixed_group,
  int fixed_grouping_method,
  int fixed_mask)
{
  fixed_grouping_ = fixed_group < 0 ? nullptr : &group[fixed_grouping_method];
  fixed_group_ = fixed_group;
  fixed_grouping_method_ = fixed_grouping_method;
  fixed_mask_ = fixed_mask;
  auto* multi = atom.partitions;
  if (multi) {
    multi->synchronize();
    totals_.resize(multi->number_of_partitions());
  }
  compute(force, box, atom, atom.position_per_atom, group);
  fixed_grouping_ = nullptr;
  if (multi) {
    multi->check_box(box);
    multi->synchronize();
  }
}

void Minimizer::initialize_reduction(int width, bool pinned)
{
  if (totals_.empty())
    totals_.resize(1);
  const int count = static_cast<int>(totals_.size());
  if (count > 1 || pinned)
    partial_.resize(width * count);
  Local_Atom_Range::resize_partials(totals_, width);
}

void Minimizer::collect(int p, int width, gpuStream_t stream)
{
  if (stream)
    totals_[p].copy_to_host_async(partial_.data() + p * totals_[p].size(), width, stream);
}

void Minimizer::combine(
  Atom& atom, int width, double* result, gpuStream_t stream, std::initializer_list<int> maxima)
{
  std::fill_n(result, width, 0.0);
  if (!atom.partitions && !stream) {
    if (atom.number_of_atoms)
      totals_[0].copy_to_host(result, width);
    return;
  }
  for (auto local_atoms : get_local_atoms(atom, stream)) {
    if (!local_atoms.atom.number_of_atoms)
      continue;
    CHECK(gpuStreamSynchronize(local_atoms.stream));
    check_gpu_errors();
    const double* values = partial_.data() + local_atoms.index * totals_[local_atoms.index].size();
    for (int i = 0; i < width; ++i) {
      const bool maximum = std::find(maxima.begin(), maxima.end(), i) != maxima.end();
      result[i] = maximum ? std::max(result[i], values[i]) : result[i] + values[i];
    }
  }
}

Minimizer::Properties Minimizer::measure(Atom& atom, bool cell, gpuStream_t stream)
{
  const int width = cell ? width_max : 2;
  for (auto local_atoms : get_local_atoms(atom, stream)) {
    const auto& atom_data = local_atoms.atom;
    if (!atom_data.number_of_atoms)
      continue;
    reduce_properties<<<width, 1024, 0, local_atoms.stream>>>(
      atom_data.number_of_atoms,
      fixed_components(local_atoms),
      atom_data.force_per_atom.data(),
      atom_data.potential_per_atom.data(),
      atom_data.virial_per_atom.data(),
      totals_[local_atoms.index].data());
    GPU_CHECK_KERNEL
    collect(local_atoms.index, width, local_atoms.stream);
  }
  double result[width_max];
  combine(atom, width, result, stream, {0});
  Properties values = {};
  values.force_max = result[0];
  values.energy = result[1];
  if (cell)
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
  if (atom.partitions) {
    force.compute(box, atom, group, Force::Evaluation::Minimization);
    return measure(atom, cell);
  }
  force.compute(
    atom.number_of_atoms,
    box,
    position_per_atom,
    atom.type,
    group,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom);
  return measure(atom, cell);
}
