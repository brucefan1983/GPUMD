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

/*--------------------------------------------------------------------------------------------------
Single-potential evaluation for active learning and observer output.

Major contributors:
  Zheyong Fan: Initial implementation.
--------------------------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "force/single_potential.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "potential_evaluator.cuh"

void Potential_Evaluator::resize(const int number_of_atoms)
{
  const auto N = static_cast<size_t>(number_of_atoms);
  if (potential_per_atom_.size() == N) {
    return;
  }
  potential_per_atom_.resize(N);
  force_per_atom_.resize(3 * N);
  virial_per_atom_.resize(9 * N);
  thermo_.resize(8);
}

const GPU_Vector<double>&
Potential_Evaluator::prepare_positions(const Force& force, const Box& box, const Atom& atom)
{
  return force.apply_pbc(box, atom.position_per_atom, position_per_atom_);
}

void Potential_Evaluator::compute(
  Potential& potential,
  Box& box,
  const GPU_Vector<double>& positions,
  const Atom& atom,
  const std::vector<Group>& group,
  const float temperature)
{
  compute_single_potential(
    potential,
    box,
    positions,
    atom,
    group,
    potential_per_atom_,
    force_per_atom_,
    virial_per_atom_,
    temperature);
}

void Potential_Evaluator::find_thermo(
  Integrate& integrate, const Box& box, const Atom& atom, const std::vector<Group>& group)
{
  integrate.find_thermo(
    box.get_volume(),
    group,
    atom.mass,
    potential_per_atom_,
    atom.velocity_per_atom,
    virial_per_atom_,
    thermo_);
}
