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

#include "action.cuh"
#include "force/force.cuh"
#include "sample.cuh"

Action::Action(void) = default;

Action::~Action(void) = default;

void Action::bind(Measure_Sample& sample)
{
  sample_ = &sample;
  if (unwrapped_interval_ && sample.multigpu())
    sample.multigpu()->enable_unwrapped_position();
}

bool Action::distributed() const { return sample_ && sample_->multigpu(); }

bool Action::sync_after_end_of_step() const
{
  if (
    sample_data_ == Sample::Local && distributed() && sample_->multigpu()->uses_partition_streams())
    return false;
  return sync_after_end_of_step_;
}

int Action::local_count() const
{
  return distributed() ? sample_->multigpu()->number_of_partitions() : 1;
}

const GPU_Vector<float>& Action::model_bec(Atom& atom, Force& force) const
{
  return distributed() ? atom.model_bec : force.get_potential(0).get_bec_reference();
}

const GPU_Vector<float>& Action::model_charge(Atom& atom, Force& force) const
{
  return distributed() ? atom.model_charge : force.get_potential(0).get_charge_reference();
}

void Action::share_sum(std::vector<GPU_Vector<double>>& partial, size_t width, bool broadcast)
{
  if (distributed())
    sample_->multigpu()->reduce_locals(
      partial.data(),
      host_values_,
      width,
      broadcast ? MultiGPU::Result::All : MultiGPU::Result::Root);
}

void Action::accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width)
{
  if (distributed())
    sample_->multigpu()->reduce_locals(partial.data(), host_values_, width, MultiGPU::Result::Host);
  else {
    host_values_.resize(width);
    partial[0].copy_to_host(host_values_.data(), width);
  }
  for (int i = 0; i < width; ++i)
    total[i] += host_values_[i];
}

static __global__ void gpu_add_atom_forces(int n, const double* contribution, double* force)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    for (int d = 0; d < 3; ++d)
      force[d * n + i] += contribution[d * n + i];
}

void Action::add_atom_forces(Atom& atom, Atom_State<double, true>& forces)
{
  for (auto local_atoms : get_local_atoms(atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_add_atom_forces<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      n, forces.data(local_atoms.index), local_atoms.atom.force_per_atom.data());
    GPU_CHECK_KERNEL
  }
}
