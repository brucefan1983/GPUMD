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

#pragma once
#include "minimizer.cuh"

class Minimizer_SD : public Minimizer
{
public:
  Minimizer_SD(
    const int fixed_group,
    const int fixed_grouping_method,
    const int number_of_atoms,
    const int number_of_steps,
    const double force_tolerance)
    : Minimizer(
        fixed_group, fixed_grouping_method, number_of_atoms, number_of_steps, force_tolerance)
  {
    position_per_atom_temp_.resize(static_cast<size_t>(number_of_atoms) * 3);
    potential_per_atom_temp_.resize(number_of_atoms);
    force_per_atom_temp_.resize(static_cast<size_t>(number_of_atoms) * 3);
  }

  void compute(
    Force& force,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& position_per_atom,
    std::vector<Group>& group);
};
