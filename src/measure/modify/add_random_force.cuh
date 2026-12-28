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
#include "integrate/langevin_state.cuh"
#include "measure/action.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Add_Random_Force : public Action
{
public:
  Add_Random_Force(const std::vector<std::string>& tokens, int number_of_atoms);

  void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void reapply_force(int, const std::vector<Group>&, Atom&, Box&, Force&) override;

private:
  Langevin_State curand_states_;
  Atom_State<double, true> random_force_;
  std::vector<GPU_Vector<double>> sums_;
  int seed_;
  double force_variance_ = 0.0;

  void apply_random_force(Atom& atom);
};
