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

void Action::reduce_locals(std::vector<GPU_Vector<double>>& partial, size_t width)
{
  if (!distributed()) {
    host_values_.resize(width);
    partial[0].copy_to_host(host_values_.data(), width);
    return;
  }
  std::vector<double> previous_broadcast;
  if (width > host_values_.size()) {
    previous_broadcast.swap(host_values_);
    host_values_.resize(width);
  }
  sample_->multigpu()->reduce_sum(partial.data(), host_values_.data(), width);
}

void Action::share_sum(std::vector<GPU_Vector<double>>& partial, size_t width, bool broadcast)
{
  if (!distributed())
    return;
  reduce_locals(partial, width);
  for (auto local_atoms : make_atom_range(sample_->multigpu())) {
    if (!local_atoms.atom.number_of_atoms && local_atoms.index != 0)
      continue;
    partial[local_atoms.index].copy_from_host_async(host_values_.data(), width, local_atoms.stream);
    if (!broadcast || !local_atoms.atom.number_of_atoms)
      CHECK(gpuStreamSynchronize(local_atoms.stream));
    if (!broadcast)
      break;
  }
}

void Action::accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width)
{
  reduce_locals(partial, width);
  for (int i = 0; i < width; ++i)
    total[i] += host_values_[i];
}
