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

Action::Action(void) = default;

Action::~Action(void) = default;

const GPU_Vector<float>& Action::model_bec(Atom& atom, Force& force) const
{
  return multigpu_ ? atom.model_bec : force.get_potential(0).get_bec_reference();
}

const GPU_Vector<float>& Action::model_charge(Atom& atom, Force& force) const
{
  return multigpu_ ? atom.model_charge : force.get_potential(0).get_charge_reference();
}

void Action::share_force_sum(std::vector<GPU_Vector<double>>& partial)
{
  if (!multigpu_)
    return;
  constexpr int width = 3;
  double total[width];
  multigpu_->reduce_sum(partial.data(), total, width);
  for (auto local_atoms : make_atom_range(multigpu_))
    if (local_atoms.atom.number_of_atoms)
      partial[local_atoms.index].copy_from_host_async(total, width, local_atoms.stream);
  for (auto local_atoms : make_atom_range(multigpu_))
    if (local_atoms.atom.number_of_atoms)
      CHECK(gpuStreamSynchronize(local_atoms.stream));
}

void Action::accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width)
{
  const double* values = nullptr;
  if (multigpu_) {
    values = multigpu_->read_partials(partial.data(), width);
  } else {
    host_values_.resize(width);
    partial[0].copy_to_host(host_values_.data(), width);
    values = host_values_.data();
  }
  for (int p = 0; p < local_count(); ++p)
    for (int d = 0; d < width; ++d)
      total[d] += values[p * width + d];
}
