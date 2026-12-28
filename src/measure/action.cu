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

const GPU_Vector<float>& Action::model_bec(Atom&, Force& force) const
{
  return force.get_potential(0).get_bec_reference();
}

const GPU_Vector<float>& Action::model_charge(Atom&, Force& force) const
{
  return force.get_potential(0).get_charge_reference();
}

void Action::accumulate_locals(std::vector<GPU_Vector<double>>& partial, double* total, int width)
{
  host_values_.resize(width);
  partial[0].copy_to_host(host_values_.data(), width);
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
  forces.update();
  for (auto local_atoms : get_local_atoms(atom)) {
    const int n = local_atoms.atom.number_of_atoms;
    if (!n)
      continue;
    gpu_add_atom_forces<<<(n - 1) / 128 + 1, 128, 0, local_atoms.stream>>>(
      n, forces.data(local_atoms.index), local_atoms.atom.force_per_atom.data());
    GPU_CHECK_KERNEL
  }
}
